//! The submitting thread's two big stages in parts (`VICTORY_SUBMIT_FINE=1`,
//! off by default; in every build): "copies in the card's memory" and the
//! flushes of refreshes, each timed part by part, so that one run names
//! where their milliseconds go.
//!
//! Why: outdoors the frame line gave 8-14 ms a frame to "copies in the
//! card's memory" while the taking of sends, the only part of it with a
//! timer, was 1.1-4.6 ms (9.5 MB a frame with `VICTORY_TAKE_FINE`); and
//! 15.5-15.8 ms to the refreshes in 43-50 flushes, of which only the wall
//! time was known, beside the guards' lock line (refresh threads 15.6 ms
//! waiting for it, 19.5 ms holding it, summed over threads). What the other
//! 5-10 ms of the first are (the declared writes, the list that sends, its
//! hash passes, `Close` and `ExecuteCommandLists`, the compare's list, the
//! wait for the snapshots) and how a flush's wall time splits (sifting,
//! asking ahead, the wake and the wait for the helpers, and on all threads
//! the asking of each refresh against its bytes) is what the two lines say.
//!
//! Cost: off, one load of a flag at each part. On, two clock reads a part:
//! some sixty a submission on the submitting thread and four a refresh that
//! copies on whichever thread runs it (about 25 ns each).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the parts are timed (`VICTORY_SUBMIT_FINE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_FINE").is_some_and(|v| v == "1"))
}

/// What each number counts since the last line: nanoseconds, but for those
/// named `N_` (counts) and `B_` (bytes).
pub(crate) mod at {
    // "Copies in the card's memory", on the submitting thread.
    /// Flights settled because the compare's results ran low.
    pub(crate) const CARD_SETTLE: usize = 0;
    /// Writes through picked views declared, the lists' declared writes taken.
    pub(crate) const CARD_DECLARE: usize = 1;
    /// The wait for the order of the queue.
    pub(crate) const CARD_ORDER: usize = 2;
    /// The declared ranges sifted and joined with the picked ones.
    pub(crate) const CARD_SIFT: usize = 3;
    /// The changed ranges of the CPU sides gathered.
    pub(crate) const CARD_DIRTY: usize = 4;
    /// Buffers of hashes made for copies declared for the first time.
    pub(crate) const CARD_BEFORE: usize = 5;
    /// The bytes taken out of the CPU sides (`host::send::take`).
    pub(crate) const CARD_TAKE: usize = 6;
    /// The list that sends found and reset.
    pub(crate) const SYNC_LIST: usize = 7;
    /// Its copies and scatter passes recorded.
    pub(crate) const SYNC_SENDS: usize = 8;
    /// Its hash passes planned and recorded.
    pub(crate) const SYNC_HASH: usize = 9;
    /// Closed, the long runs' copies waited for.
    pub(crate) const SYNC_CLOSE: usize = 10;
    /// `ExecuteCommandLists` of it.
    pub(crate) const SYNC_EXEC: usize = 11;
    /// The compare's ranges planned and their slots taken.
    pub(crate) const CHECK_PLAN: usize = 12;
    /// The compare's list recorded and closed.
    pub(crate) const CHECK_LIST: usize = 13;
    /// The wait for the snapshots taken beside.
    pub(crate) const CARD_SNAPPED: usize = 14;
    /// The plan for two queues.
    pub(crate) const CARD_PROBE: usize = 15;
    /// The copies in the lists put into the references.
    pub(crate) const CARD_PLACED: usize = 16;
    /// Copies with something to send; their ranges; declared ranges; pieces
    /// hashed behind the sends; ranges compared.
    pub(crate) const N_DIRTY: usize = 17;
    pub(crate) const N_DIRTY_RANGES: usize = 18;
    pub(crate) const N_DECLARED: usize = 19;
    pub(crate) const N_HASHED: usize = 20;
    pub(crate) const N_COMPARED: usize = 21;

    // The flushes of refreshes, on the submitting thread.
    /// Textures brought up to date.
    pub(crate) const FLUSH_TEXTURES: usize = 22;
    /// Refreshes known to copy nothing sifted out.
    pub(crate) const FLUSH_SIFT: usize = 23;
    /// The write watch asked ahead for those left.
    pub(crate) const FLUSH_ASK: usize = 24;
    /// The refreshes spread over threads: all of it, and the submitting
    /// thread's own refreshes among it (the rest is the wake and the wait
    /// for the helpers' last).
    pub(crate) const FLUSH_WIDE: usize = 25;
    pub(crate) const FLUSH_WIDE_MINE: usize = 26;
    /// The refreshes of a flush done one after the other.
    pub(crate) const FLUSH_SERIAL: usize = 27;
    /// Flushes spread over threads, their refreshes; flushes done on the
    /// submitting thread alone, their refreshes.
    pub(crate) const N_WIDE: usize = 28;
    pub(crate) const N_WIDE_REFRESHES: usize = 29;
    pub(crate) const N_SERIAL: usize = 30;
    pub(crate) const N_SERIAL_REFRESHES: usize = 31;

    // A refresh that has to ask, on whichever thread runs it (summed).
    /// The asking (`watch::writes`: the journal, the kernel or the guards).
    pub(crate) const UP_ASK: usize = 32;
    /// The wait for the copy's own lock.
    pub(crate) const UP_LOCK: usize = 33;
    /// The pages walked against the answer, the written parts asked.
    pub(crate) const UP_WALK: usize = 34;
    /// The bytes read from title memory and put in (compared, for a copy in
    /// the card's memory).
    pub(crate) const UP_TAKE: usize = 35;
    /// The pages' notes and the range's.
    pub(crate) const UP_STAMP: usize = 36;
    /// Memory that is not watched, copied whole.
    pub(crate) const UP_WHOLE: usize = 37;
    /// Refreshes that asked; those that took something; the bytes they
    /// took; refreshes cut around ranges shaders write.
    pub(crate) const N_ASKED: usize = 38;
    pub(crate) const N_TOOK: usize = 39;
    pub(crate) const B_TOOK: usize = 40;
    pub(crate) const N_AROUND: usize = 41;
    /// Runs taken of them, and of those the ones the copy held before.
    pub(crate) const N_RUNS: usize = 42;
    pub(crate) const N_RUNS_KNOWN: usize = 43;

    // The title's bytes put in under flights' writes
    // (`Shadow::merge_under_writes`), on the submitting thread.
    /// The copy's pending ranges taken and joined.
    pub(crate) const UNDER_PENDING: usize = 44;
    /// The asking (`watch::writes`: the journal, the kernel or the guards).
    pub(crate) const UNDER_ASK: usize = 45;
    /// The stale pages found, under the copy's lock.
    pub(crate) const UNDER_STALE: usize = 46;
    /// The wait for the reference's locks (a landing holds them).
    pub(crate) const UNDER_LOCKS: usize = 47;
    /// The pages read, compared and put in (alone or spread).
    pub(crate) const UNDER_PAGES: usize = 48;
    /// The changed runs noted for sending, the pages' notes.
    pub(crate) const UNDER_NOTED: usize = 49;
    /// Copies looked at; ranges asked about; ranges whose pages were spread
    /// over threads.
    pub(crate) const N_UNDER_COPIES: usize = 50;
    pub(crate) const N_UNDER_RANGES: usize = 51;
    pub(crate) const N_UNDER_SPREAD: usize = 52;

    // The planning of steps done on the card (`Host::card_steps`), on the
    // submitting thread.
    /// The line's written ranges taken and the lists' steps looked through.
    pub(crate) const STEPS_LOOK: usize = 53;
    /// What the steps do, the plan, the fills shown a copy at its place.
    pub(crate) const STEPS_PLAN: usize = 54;
    /// The flights' writers, a holder and a place for each step taken.
    pub(crate) const STEPS_HOLD: usize = 55;
    /// Our list found and reset, its refreshes and copies recorded, closed.
    pub(crate) const STEPS_LIST: usize = 56;
    /// The slots written, and what is kept of the plan.
    pub(crate) const STEPS_SLOTS: usize = 57;
    /// Submissions looked at; those with steps taken.
    pub(crate) const N_STEPS_LOOKED: usize = 58;
    pub(crate) const N_STEPS_TAKEN: usize = 59;

    pub(crate) const COUNT: usize = 60;
}

static ALL: [AtomicU64; at::COUNT] = [const { AtomicU64::new(0) }; at::COUNT];

/// Adds `value` to number `slot` (the caller asked [`on`]).
pub(crate) fn add(slot: usize, value: u64) {
    ALL[slot].fetch_add(value, Relaxed);
}

/// Adds `value` to number `slot` if the parts are timed.
pub(crate) fn count(slot: usize, value: u64) {
    if on() {
        add(slot, value);
    }
}

/// One thread's clock from part to part: each [`Lap::part`] counts the time
/// since the last one (or the beginning). Nothing if the parts are not timed.
pub(crate) struct Lap(Option<std::time::Instant>);

impl Lap {
    pub(crate) fn begin() -> Lap {
        Lap(on().then(std::time::Instant::now))
    }

    /// What came since the last part was `slot`'s.
    pub(crate) fn part(&mut self, slot: usize) {
        if let Some(last) = &mut self.0 {
            let now = std::time::Instant::now();
            add(slot, (now - *last).as_nanos() as u64);
            *last = now;
        }
    }

    /// What came since the last part is nobody's.
    pub(crate) fn skip(&mut self) {
        if let Some(last) = &mut self.0 {
            *last = std::time::Instant::now();
        }
    }

    /// Whether it counts.
    pub(crate) fn runs(&self) -> bool {
        self.0.is_some()
    }
}

/// The two lines, per frame; called at each frame-rate line with its frames.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let v: [f64; at::COUNT] = std::array::from_fn(|i| ALL[i].swap(0, Relaxed) as f64 / frames);
    let ms = |i: usize| v[i] / 1e6;
    let card: f64 = (at::CARD_SETTLE..=at::CARD_PLACED).map(ms).sum();
    tracing::info!(
        "copies in the card's memory in parts, per frame, the submitting thread (VICTORY_SUBMIT_FINE=1): {card:.2} ms timed: \
         {:.2} settling flights for the compare's room, {:.2} declaring writes (picked views, the lists' declared ranges: {:.0}), \
         {:.2} waiting for the queue's order, {:.2} sifting the declared ranges, {:.2} gathering what changed ({:.0} copies, \
         {:.0} ranges), {:.2} making buffers of hashes, {:.2} taking the bytes out of the CPU sides; the list that sends: \
         {:.2} found and reset, {:.2} recording copies and scatter passes, {:.2} planning and recording hash passes ({:.0} \
         pieces), {:.2} closing it, {:.2} in ExecuteCommandLists; the compare: {:.2} planning its ranges ({:.0}), {:.2} \
         recording and closing its list; {:.2} waiting for snapshots, {:.2} the plan for two queues, {:.2} putting the lists' \
         copies into the references",
        ms(at::CARD_SETTLE),
        ms(at::CARD_DECLARE),
        v[at::N_DECLARED],
        ms(at::CARD_ORDER),
        ms(at::CARD_SIFT),
        ms(at::CARD_DIRTY),
        v[at::N_DIRTY],
        v[at::N_DIRTY_RANGES],
        ms(at::CARD_BEFORE),
        ms(at::CARD_TAKE),
        ms(at::SYNC_LIST),
        ms(at::SYNC_SENDS),
        ms(at::SYNC_HASH),
        v[at::N_HASHED],
        ms(at::SYNC_CLOSE),
        ms(at::SYNC_EXEC),
        ms(at::CHECK_PLAN),
        v[at::N_COMPARED],
        ms(at::CHECK_LIST),
        ms(at::CARD_SNAPPED),
        ms(at::CARD_PROBE),
        ms(at::CARD_PLACED),
    );
    let flush: f64 = [at::FLUSH_TEXTURES, at::FLUSH_SIFT, at::FLUSH_ASK, at::FLUSH_WIDE, at::FLUSH_SERIAL].into_iter().map(ms).sum();
    let threads: f64 = (at::UP_ASK..=at::UP_WHOLE).map(ms).sum();
    tracing::info!(
        "flushes of refreshes in parts, per frame (VICTORY_SUBMIT_FINE=1): {flush:.2} ms of the submitting thread: {:.2} \
         textures, {:.2} sifting out what copies nothing, {:.2} asking the write watch ahead, {:.2} in {:.1} flushes spread \
         over threads ({:.0} refreshes; {:.2} of it the submitting thread's own refreshes, the rest the wake and the wait for \
         the helpers), {:.2} in {:.1} flushes done alone ({:.0} refreshes). The refreshes that ask, summed over all threads: \
         {threads:.2} ms in {:.0} ({:.0} took something, {:.2} MB in {:.0} runs, {:.0} of them held before; {:.0} cut around \
         shader writes): {:.2} asking (journal, kernel or guards), {:.2} waiting for the copy's lock, {:.2} walking pages and \
         asking written parts, {:.2} reading and putting in the bytes, {:.2} noting pages, {:.2} copying unwatched memory whole",
        ms(at::FLUSH_TEXTURES),
        ms(at::FLUSH_SIFT),
        ms(at::FLUSH_ASK),
        ms(at::FLUSH_WIDE),
        v[at::N_WIDE],
        v[at::N_WIDE_REFRESHES],
        ms(at::FLUSH_WIDE_MINE),
        ms(at::FLUSH_SERIAL),
        v[at::N_SERIAL],
        v[at::N_SERIAL_REFRESHES],
        v[at::N_ASKED],
        v[at::N_TOOK],
        v[at::B_TOOK] / 1e6,
        v[at::N_RUNS],
        v[at::N_RUNS_KNOWN],
        v[at::N_AROUND],
        ms(at::UP_ASK),
        ms(at::UP_LOCK),
        ms(at::UP_WALK),
        ms(at::UP_TAKE),
        ms(at::UP_STAMP),
        ms(at::UP_WHOLE),
    );
    let under: f64 = (at::UNDER_PENDING..=at::UNDER_NOTED).map(ms).sum();
    let steps: f64 = (at::STEPS_LOOK..=at::STEPS_SLOTS).map(ms).sum();
    tracing::info!(
        "the title's bytes under flights' writes in parts, per frame, the submitting thread (VICTORY_SUBMIT_FINE=1): \
         {under:.2} ms in {:.0} copies and {:.0} ranges: {:.2} taking the pending ranges, {:.2} asking (journal, kernel or \
         guards), {:.2} finding stale pages, {:.2} waiting for the reference's locks, {:.2} reading, comparing and putting in \
         pages ({:.1} ranges spread over threads), {:.2} noting runs and pages. The planning of steps done on the card in \
         parts: {steps:.2} ms in {:.1} submissions looked at, {:.1} with steps taken: {:.2} looking through the lists' steps, \
         {:.2} the plan, {:.2} writers, holders and places, {:.2} our list (reset, refreshes, copies, closed), {:.2} the slots \
         and what is kept",
        v[at::N_UNDER_COPIES],
        v[at::N_UNDER_RANGES],
        ms(at::UNDER_PENDING),
        ms(at::UNDER_ASK),
        ms(at::UNDER_STALE),
        ms(at::UNDER_LOCKS),
        ms(at::UNDER_PAGES),
        v[at::N_UNDER_SPREAD],
        ms(at::UNDER_NOTED),
        v[at::N_STEPS_LOOKED],
        v[at::N_STEPS_TAKEN],
        ms(at::STEPS_LOOK),
        ms(at::STEPS_PLAN),
        ms(at::STEPS_HOLD),
        ms(at::STEPS_LIST),
        ms(at::STEPS_SLOTS),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Off (the tests' environment does not set it): a lap counts nothing.
    #[test]
    fn a_lap_counts_nothing_when_off() {
        if on() {
            return;
        }
        let mut lap = Lap::begin();
        assert!(!lap.runs());
        lap.part(at::CARD_TAKE);
        lap.skip();
        count(at::N_DIRTY, 3);
        assert_eq!(ALL[at::CARD_TAKE].load(Relaxed), 0);
        assert_eq!(ALL[at::N_DIRTY].load(Relaxed), 0);
    }
}
