//! How often the card reads each host copy of title memory, and which
//! windows of it should lie in the card's own memory for that.
//!
//! A host copy the card has no room for is a buffer in the PC's memory that
//! shaders read over the bus (`crate::shadow`: one side). Which windows get
//! the card's room was decided once, by the order draws first asked for
//! them, and a window turned away stayed in the PC's memory for good; on a
//! 16 GB card that is 94-99 % full nothing is placed any more a minute into
//! the world. What was never measured on this line is how much of the
//! card's time in the title's lists those reads are: every figure for it is
//! another machine's or a captured frame's (`shadow::cards`,
//! `shadow::window_mapped_most`, docs/unified-memory-audit.md 3.2).
//!
//! Two switches, both off:
//!
//! - `VICTORY_WINDOW_HEAT=1` (any build) only counts. Every range a draw or a
//!   dispatch reads passes `Shadow::refresh`; there each copy notes the ask
//!   and which of its 64 pieces the range lies in, by frame. The line
//!   `window heat:` with each frame-rate line says how many copies were
//!   read, how many asks and about how many bytes a frame fell on copies in
//!   the card's memory and on copies in the PC's, and the hottest of the
//!   latter by size and count (no addresses, no names).
//! - `VICTORY_WINDOW_PROMOTE=1` moves windows by that count
//!   (`shadow::heat_round`, once a second on a thread of its own): the
//!   windows read most go to the card within `VICTORY_WINDOW_PROMOTE_MB`,
//!   cold ones on the card give their room up, and nothing goes there while
//!   the card has less than `VICTORY_WINDOW_PROMOTE_FLOOR_MB` free. The
//!   decisions are [`plan`], a function of the counts alone.
//!
//! shortcut: the bytes are an estimate. A range marks the pieces (a 64th of
//! the copy, 64 KiB of a 4 MiB window) it lies in, each once a frame, so a
//! vertex buffer of which a draw fetches a few vertices counts whole, and an
//! ask to the copy's end (a root view: its length is not known) counts as
//! the one piece it begins in. Ranges read through descriptor slots that no
//! draw brought up to date this frame are not seen at all.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};

use crate::shadow::Shadow;

/// `VICTORY_WINDOW_HEAT=1`: the count and its line.
pub(crate) fn heat_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_HEAT").is_some_and(|v| v == "1"))
}

/// `VICTORY_WINDOW_PROMOTE=1`: windows move by the count. Named in
/// `VICTORY_AB` it may change while the title runs: off, nothing moves any
/// more and no room is asked of the texture queue, and the windows moved
/// stay where they are, so a phase is not the run without the switch.
pub(crate) fn promote_on() -> bool {
    crate::asked_for!("VICTORY_WINDOW_PROMOTE")
}

/// Whether the switch is set or named at all (the count then runs through
/// the phases it is off in too).
fn promote_named() -> bool {
    static NAMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NAMED.get_or_init(|| {
        #[cfg(any(feature = "diagnostics", feature = "ab"))]
        if crate::ab::bit("VICTORY_WINDOW_PROMOTE").is_some() {
            return true;
        }
        std::env::var_os("VICTORY_WINDOW_PROMOTE").is_some_and(|v| v == "1")
    })
}

/// Whether asks are counted.
#[inline]
pub(crate) fn counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| heat_on() || promote_named())
}

/// Whether windows may be moved at all in this run.
pub(crate) fn promote_set() -> bool {
    promote_named()
}

fn mb(name: &str, unset: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(unset) << 20
}

/// The most bytes of windows' sides in the card's memory with the switch,
/// those placed at first use counted too (`VICTORY_WINDOW_PROMOTE_MB`, 2048).
pub(crate) fn promote_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| mb("VICTORY_WINDOW_PROMOTE_MB", 2048))
}

/// What the card must have free of its budget, in bytes, after a window
/// goes there (`VICTORY_WINDOW_PROMOTE_FLOOR_MB`, 256): over its budget the
/// system moves the process's card memory out, which costs more than any
/// read over the bus.
pub(crate) fn promote_floor() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| mb("VICTORY_WINDOW_PROMOTE_FLOOR_MB", 256))
}

/// The pieces a copy is cut into for the count.
const PIECES: u64 = 64;

/// What a copy knows of its reads.
#[derive(Default)]
pub(crate) struct Heat {
    /// The frame `pieces` is of.
    frame: AtomicU32,
    /// The pieces asked for in that frame, a bit each.
    pieces: AtomicU64,
    /// Asks since the copy was made.
    binds: AtomicU64,
    /// Of them, asks to the copy's end.
    tails: AtomicU64,
    /// Bytes of the pieces asked for, summed over the frames gone by.
    bytes: AtomicU64,
    /// Whether the copy is on the list for the next line.
    listed: AtomicBool,
    /// `binds`, `tails` and `bytes` at the last line.
    said: [AtomicU64; 3],
    /// `binds` and `bytes` at the last round.
    planned: [AtomicU64; 2],
    /// Bytes read a frame, in KiB, smoothed over the rounds ([`smoothed`]).
    score: AtomicU32,
    /// Asks a frame, smoothed likewise.
    asks: AtomicU32,
    /// The round the window was moved in (0: never).
    moved: AtomicU32,
}

/// The bytes of one piece of a copy of `len` bytes.
fn piece(len: u64) -> u64 {
    len.div_ceil(PIECES).max(1)
}

/// The pieces of a copy of `len` bytes that `[at, at + bytes)` lies in, a
/// bit each; one that reaches the copy's end from more than a piece before
/// it (`tail`) is the piece it begins in.
fn pieces_of(len: u64, at: u64, bytes: u64) -> (u64, bool) {
    let piece = piece(len);
    let first = (at / piece).min(PIECES - 1);
    let tail = bytes > piece && at + bytes >= len;
    let last = if tail { first } else { ((at + bytes.max(1) - 1) / piece).min(PIECES - 1) };
    let n = last - first + 1;
    let bits = if n >= 64 { u64::MAX } else { ((1u64 << n) - 1) << first };
    (bits, tail)
}

impl Heat {
    /// The pieces of a frame gone by go into the sum.
    fn fold(&self, frame: u32, len: u64) {
        if self.frame.load(Relaxed) != frame {
            self.frame.store(frame, Relaxed);
            let was = self.pieces.swap(0, Relaxed);
            if was != 0 {
                self.bytes.fetch_add((u64::from(was.count_ones()) * piece(len)).min(len), Relaxed);
            }
        }
    }

    /// An ask for `[at, at + bytes)` of the copy of `len` bytes in `frame`.
    /// Whether the copy is to be put on the list for the line.
    pub(crate) fn asked(&self, frame: u32, len: u64, at: u64, bytes: u64) -> bool {
        self.fold(frame, len);
        let (bits, tail) = pieces_of(len, at, bytes);
        // (Read first: most asks of a frame find their pieces set.)
        if self.pieces.load(Relaxed) & bits != bits {
            self.pieces.fetch_or(bits, Relaxed);
        }
        self.binds.fetch_add(1, Relaxed);
        if tail {
            self.tails.fetch_add(1, Relaxed);
        }
        !self.listed.load(Relaxed) && !self.listed.swap(true, Relaxed)
    }

    /// Asks, asks to the end and bytes since the last line.
    fn since_said(&self, frame: u32, len: u64) -> [u64; 3] {
        self.fold(frame, len);
        self.listed.store(false, Relaxed);
        let now = [self.binds.load(Relaxed), self.tails.load(Relaxed), self.bytes.load(Relaxed)];
        std::array::from_fn(|i| now[i] - self.said[i].swap(now[i], Relaxed).min(now[i]))
    }

    /// A round: the score takes what was read in the `frames` since the
    /// last one. The score (KiB a frame) and the asks a frame.
    pub(crate) fn round(&self, frame: u32, len: u64, frames: u64) -> (u32, u32) {
        self.fold(frame, len);
        let now = [self.binds.load(Relaxed), self.bytes.load(Relaxed)];
        let [binds, bytes] = std::array::from_fn(|i| now[i] - self.planned[i].swap(now[i], Relaxed).min(now[i]));
        let frames = frames.max(1);
        let score = smoothed(self.score.load(Relaxed), (bytes / frames) >> 10);
        let asks = smoothed(self.asks.load(Relaxed), binds / frames);
        self.score.store(score, Relaxed);
        self.asks.store(asks, Relaxed);
        (score, asks)
    }

    /// The round the window was moved in.
    pub(crate) fn moved(&self) -> u32 {
        self.moved.load(Relaxed)
    }

    /// The window `from` became this one in `round`: its score goes along.
    pub(crate) fn moved_from(&self, from: &Heat, round: u32) {
        self.score.store(from.score.load(Relaxed), Relaxed);
        self.asks.store(from.asks.load(Relaxed), Relaxed);
        self.moved.store(round, Relaxed);
    }
}

/// A score after a round that measured `now`: three parts of the old, one
/// of the new, so that one busy second moves nothing and a window read
/// every frame is there after a few.
fn smoothed(was: u32, now: u64) -> u32 {
    ((u64::from(was) * 3 + now.min(u64::from(u32::MAX))) / 4) as u32
}

/// Where a copy's bytes are for the shaders that read it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Lies {
    /// The card's own memory, sent there from a side in the PC's.
    Card,
    /// The card's memory the CPU maps.
    Mapped,
    /// The PC's memory, read over the bus.
    Pc,
    /// Title memory itself, read over the bus.
    InPlace,
}

/// The copies asked for since the last line.
static LISTED: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// A draw or a dispatch reads `[address, address + len)` of `shadow`.
pub(crate) fn bound(shadow: &Arc<Shadow>, address: u64, len: u64) {
    let (start, bytes) = shadow.span();
    let frame = crate::frame::current() as u32;
    if shadow.heat().asked(frame, bytes, address.saturating_sub(start), len) && heat_on() {
        LISTED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
    }
}

/// What the line says of the copies in one place.
#[derive(Default, Clone, Copy)]
struct Sum {
    copies: u64,
    windows: u64,
    size: u64,
    binds: u64,
    tails: u64,
    bytes: u64,
}

/// One copy for the line: its bytes, whether a window, asks, asks to the
/// end and bytes read since the last line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Read {
    size: u64,
    window: bool,
    binds: u64,
    tails: u64,
    bytes: u64,
}

/// Of `reads`, hottest first: the bytes of the copies that carry a half,
/// four fifths and nine tenths of all the bytes read.
fn carried(reads: &[Read]) -> [u64; 3] {
    let all: u64 = reads.iter().map(|r| r.bytes).sum();
    let mut out = [0u64; 3];
    let (mut size, mut bytes) = (0u64, 0u64);
    let mut next = 0;
    for r in reads {
        size += r.size;
        bytes += r.bytes;
        while next < 3 && bytes * 10 >= all * [5, 8, 9][next] {
            out[next] = size;
            next += 1;
        }
    }
    out
}

/// Hottest first: by bytes read, then asks, then size.
fn hottest_first(reads: &mut [Read]) {
    reads.sort_unstable_by_key(|r| (std::cmp::Reverse(r.bytes), std::cmp::Reverse(r.binds), r.size, r.window));
}

/// The line `window heat:`, with each frame-rate line of `frames` frames.
pub(crate) fn line(frames: f64) {
    if !heat_on() {
        return;
    }
    const TOP: usize = 8;
    let listed = std::mem::take(&mut *LISTED.lock().unwrap_or_else(|e| e.into_inner()));
    let frame = crate::frame::current() as u32;
    let mut sums = [Sum::default(); 4];
    let mut pc: Vec<Read> = Vec::new();
    for shadow in listed.iter().filter_map(Weak::upgrade) {
        let (_, size) = shadow.span();
        let [binds, tails, bytes] = shadow.heat().since_said(frame, size);
        let lies = shadow.lies();
        let sum = &mut sums[lies as usize];
        sum.copies += 1;
        sum.windows += u64::from(shadow.is_window());
        sum.size += size;
        sum.binds += binds;
        sum.tails += tails;
        sum.bytes += bytes;
        if lies == Lies::Pc {
            pc.push(Read { size, window: shadow.is_window(), binds, tails, bytes });
        }
    }
    hottest_first(&mut pc);
    let [half, most, nearly] = carried(&pc);
    let per = |n: u64| n as f64 / frames;
    let mbs = |n: u64| n as f64 / frames / 1e6;
    let said = |s: &Sum| {
        format!(
            "{} copies ({} windows, {} MB), {:.0} asks a frame ({:.0} to the copy's end), about {:.1} MB read a frame",
            s.copies,
            s.windows,
            s.size >> 20,
            per(s.binds),
            per(s.tails),
            mbs(s.bytes)
        )
    };
    let top: Vec<String> = pc
        .iter()
        .take(TOP)
        .map(|r| {
            format!(
                "{} KiB {} {:.0} asks {:.2} MB",
                r.size >> 10,
                if r.window { "window" } else { "buffer" },
                per(r.binds),
                mbs(r.bytes)
            )
        })
        .collect();
    tracing::info!(
        "window heat: host copies of title memory read by draws and dispatches since the last line (VICTORY_WINDOW_HEAT): \
         in the card's memory {}; in card memory the CPU maps {}; in the PC's memory, read over the bus, {}; title memory in place {}. \
         Of those in the PC's memory the hottest {} MB carry half of the bytes read, {} MB four fifths, {} MB nine tenths; \
         the hottest, a frame: {}",
        said(&sums[Lies::Card as usize]),
        said(&sums[Lies::Mapped as usize]),
        said(&sums[Lies::Pc as usize]),
        said(&sums[Lies::InPlace as usize]),
        half >> 20,
        most >> 20,
        nearly >> 20,
        if top.is_empty() { "none".to_string() } else { top.join("; ") },
    );
}

/// A window as a round sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Seen {
    /// The window's own number (`Shadow::id`).
    pub id: u64,
    pub bytes: u64,
    /// KiB read a frame, smoothed.
    pub score: u32,
    /// Asks a frame, smoothed.
    pub asks: u32,
    pub on_card: bool,
    /// Whether it can be moved now: to the card, any window nothing wrote;
    /// off it, one that no list and no descriptor slot holds.
    pub movable: bool,
    /// Rounds since it was last moved (`u32::MAX`: never).
    pub rested: u32,
}

/// What a round may do.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// The most bytes of windows on the card.
    pub most: u64,
    /// Bytes of windows on the card now.
    pub on_card: u64,
    /// Bytes the card has free above its floor.
    pub free: u64,
    /// The most windows moved each way.
    pub at_once: usize,
}

/// A round's decisions.
#[derive(Default, PartialEq, Eq, Debug)]
pub(crate) struct Plan {
    /// To the card, hottest first.
    pub promote: Vec<u64>,
    /// Off the card, coldest first.
    pub demote: Vec<u64>,
    /// Bytes of hot windows that had room under `most` but found the card
    /// too full: what the texture queue is asked to leave.
    pub waiting: u64,
}

/// A window goes to the card only from this score on (KiB read a frame).
pub(crate) const HOT: u32 = 64;
/// A window comes off the card for a hotter one only if that one reads this
/// many times as much and [`HOT`] more.
const TIMES: u32 = 2;
/// Rounds a window stays on the card at least.
pub(crate) const STAY: u32 = 8;
/// Rounds a window taken off the card stays off at least.
pub(crate) const REST: u32 = 16;

/// The round's decisions for `seen`: a function of its arguments alone.
///
/// The hottest windows in the PC's memory go to the card while there is
/// room under `most` and the card has the bytes free. With no room under
/// `most`, the coldest window on the card that may move gives its room up
/// if the hot one reads [`TIMES`] as much and [`HOT`] more; the hot one
/// goes there in a later round, once the room is counted free. A window is
/// not moved again for [`STAY`] rounds on the card and [`REST`] off it, so
/// two windows of about one score do not change places every round.
pub(crate) fn plan(seen: &[Seen], limits: Limits) -> Plan {
    let mut out = Plan::default();
    let mut hot: Vec<&Seen> =
        seen.iter().filter(|s| !s.on_card && s.movable && s.score >= HOT && s.rested >= REST).collect();
    hot.sort_unstable_by_key(|s| (std::cmp::Reverse(s.score), std::cmp::Reverse(s.asks), s.id));
    let mut cold: Vec<&Seen> = seen.iter().filter(|s| s.on_card && s.movable && s.rested >= STAY).collect();
    cold.sort_unstable_by_key(|s| (s.score, s.asks, s.id));
    let mut cold = cold.into_iter();
    let mut room = limits.most.saturating_sub(limits.on_card);
    let mut free = limits.free;
    // Over the most (it was lowered, or windows placed at first use took
    // more): the coldest go first.
    let mut over = limits.on_card.saturating_sub(limits.most);
    while over > 0 && out.demote.len() < limits.at_once {
        let Some(c) = cold.next() else { break };
        out.demote.push(c.id);
        over = over.saturating_sub(c.bytes);
    }
    let mut next_cold = cold.next();
    for h in hot {
        if out.promote.len() >= limits.at_once {
            break;
        }
        if h.bytes <= room {
            room -= h.bytes;
            if h.bytes <= free {
                free -= h.bytes;
                out.promote.push(h.id);
            } else {
                out.waiting += h.bytes;
            }
            continue;
        }
        // No room under the most: the coldest gives up its own, if this one
        // is that much hotter. (Hottest first against coldest first: once
        // one pair fails, every later one does.)
        let Some(c) = next_cold else { break };
        if out.demote.len() >= limits.at_once || u64::from(h.score) < u64::from(c.score) * u64::from(TIMES) + u64::from(HOT) {
            break;
        }
        out.demote.push(c.id);
        next_cold = cold.next();
    }
    out
}

/// Bytes the texture queue is asked to leave free for windows that wait
/// for room on the card ([`Plan::waiting`]), set by each round.
static WANTED: AtomicU64 = AtomicU64::new(0);

/// [`WANTED`], for `shadow::card_room_kept`.
pub(crate) fn room_wanted() -> u64 {
    if promote_set() { WANTED.load(Relaxed) } else { 0 }
}

/// A round found `bytes` of hot windows waiting for room.
pub(crate) fn want_room(bytes: u64) {
    WANTED.store(bytes, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: u64 = 4 << 20;

    #[test]
    fn a_range_marks_the_pieces_it_lies_in() {
        let piece = WINDOW / 64;
        assert_eq!(pieces_of(WINDOW, 0, 1), (1, false));
        assert_eq!(pieces_of(WINDOW, piece - 1, 2), (0b11, false));
        assert_eq!(pieces_of(WINDOW, 3 * piece, 2 * piece), (0b11 << 3, false));
        // The whole copy, asked for from its start with its length, is all of it.
        assert_eq!(pieces_of(WINDOW, 0, WINDOW), (1, true));
        // To the end from the middle (a root view): the piece it begins in.
        assert_eq!(pieces_of(WINDOW, 10 * piece + 5, WINDOW - 10 * piece - 5), (1 << 10, true));
        // The last piece alone is no tail.
        assert_eq!(pieces_of(WINDOW, 63 * piece, piece), (1 << 63, false));
        // A small copy: pieces of its own size, never none.
        assert_eq!(pieces_of(100, 99, 1), (1 << 49, false));
        assert_eq!(pieces_of(1, 0, 1), (1, false));
    }

    #[test]
    fn bytes_are_the_pieces_of_each_frame_once() {
        let heat = Heat::default();
        let piece = WINDOW / 64;
        // Frame 1: the same range a hundred times, and another once.
        for _ in 0..100 {
            heat.asked(1, WINDOW, 0, piece);
        }
        heat.asked(1, WINDOW, 5 * piece, 2 * piece);
        // Frame 2: one piece.
        assert!(!heat.asked(2, WINDOW, 0, 16));
        assert_eq!(heat.since_said(3, WINDOW), [102, 0, 4 * piece]);
        // Listed again by the next ask; nothing new until then.
        assert_eq!(heat.since_said(3, WINDOW), [0, 0, 0]);
        assert!(heat.asked(3, WINDOW, 0, 16));
        assert!(!heat.asked(3, WINDOW, 0, 16));
        assert_eq!(heat.since_said(4, WINDOW), [2, 0, piece]);
    }

    #[test]
    fn a_score_follows_what_is_read_and_fades() {
        let heat = Heat::default();
        let mut frame = 0;
        let mut round = |heat: &Heat, read: bool| {
            for _ in 0..10 {
                frame += 1;
                if read {
                    heat.asked(frame, WINDOW, 0, WINDOW / 4 - 1);
                }
            }
            heat.round(frame + 1, WINDOW, 10).0
        };
        let scores: Vec<u32> = (0..6).map(|_| round(&heat, true)).collect();
        assert!(scores.windows(2).all(|w| w[0] < w[1]), "{scores:?}");
        // A quarter of 4 MiB a frame: 1,024 KiB, neared from below.
        assert!((700..=1024).contains(&scores[5]), "{scores:?}");
        let fading: Vec<u32> = (0..12).map(|_| round(&heat, false)).collect();
        assert!(fading.windows(2).all(|w| w[0] >= w[1]), "{fading:?}");
        assert!(fading[11] < HOT, "{fading:?}");
    }

    #[test]
    fn the_hottest_megabytes_that_carry_the_reads() {
        let read = |size_mb: u64, bytes: u64| Read { size: size_mb << 20, window: true, binds: 1, tails: 0, bytes };
        let mut reads = vec![read(4, 10), read(4, 50), read(4, 30), read(4, 10)];
        hottest_first(&mut reads);
        assert_eq!(reads.iter().map(|r| r.bytes).collect::<Vec<_>>(), [50, 30, 10, 10]);
        assert_eq!(carried(&reads).map(|b| b >> 20), [4, 8, 12]);
        assert_eq!(carried(&[]), [0, 0, 0]);
    }

    fn seen(id: u64, score: u32, on_card: bool) -> Seen {
        Seen { id, bytes: WINDOW, score, asks: score / 8, on_card, movable: true, rested: u32::MAX }
    }

    const ROOMY: Limits = Limits { most: 64 << 20, on_card: 0, free: 1 << 30, at_once: 8 };

    #[test]
    fn the_hottest_go_first_and_only_the_hot() {
        let seen = [seen(1, 10, false), seen(2, 900, false), seen(3, HOT, false), seen(4, 5000, false), seen(5, 900, false)];
        let plan = plan(&seen, ROOMY);
        assert_eq!(plan, Plan { promote: vec![4, 2, 5, 3], demote: vec![], waiting: 0 });
        // A batch at a time.
        assert_eq!(super::plan(&seen, Limits { at_once: 2, ..ROOMY }).promote, [4, 2]);
    }

    #[test]
    fn nothing_goes_to_a_card_without_room_and_what_waits_is_said() {
        let seen = [seen(1, 900, false), seen(2, 800, false), seen(3, 700, false)];
        // Free for one window only: the others wait, and that is asked for.
        let plan = plan(&seen, Limits { free: WINDOW + 1, ..ROOMY });
        assert_eq!(plan, Plan { promote: vec![1], demote: vec![], waiting: 2 * WINDOW });
        // Under its floor nothing goes.
        let plan = super::plan(&seen, Limits { free: 0, ..ROOMY });
        assert_eq!(plan, Plan { promote: vec![], demote: vec![], waiting: 3 * WINDOW });
    }

    #[test]
    fn a_cold_window_gives_its_room_only_to_a_much_hotter_one() {
        let full = Limits { most: 2 * WINDOW, on_card: 2 * WINDOW, free: 1 << 30, at_once: 8 };
        // 300 against 100: twice and 64 more is 264.
        let swap = [seen(1, 100, true), seen(2, 2000, true), seen(3, 300, false)];
        assert_eq!(plan(&swap, full), Plan { promote: vec![], demote: vec![1], waiting: 0 });
        // 250 is not enough: nothing moves.
        let stay = [seen(1, 100, true), seen(2, 2000, true), seen(3, 250, false)];
        assert_eq!(plan(&stay, full), Plan::default());
        // One the lists hold stays on the card whatever its score.
        let mut held = swap;
        held[0].movable = false;
        assert_eq!(plan(&held, full), Plan::default());
        // The round after: the room is there, the hot one goes.
        let after = [seen(2, 2000, true), seen(3, 300, false)];
        let roomy = Limits { on_card: WINDOW, ..full };
        assert_eq!(plan(&after, roomy), Plan { promote: vec![3], demote: vec![], waiting: 0 });
    }

    #[test]
    fn a_window_moved_rests_before_it_moves_again() {
        let full = Limits { most: WINDOW, on_card: WINDOW, free: 1 << 30, at_once: 8 };
        let mut pair = [seen(1, 100, true), seen(2, 3000, false)];
        pair[0].rested = STAY - 1;
        assert_eq!(plan(&pair, full), Plan::default());
        pair[0].rested = STAY;
        assert_eq!(plan(&pair, full).demote, [1]);
        let mut back = [seen(1, 3000, false)];
        back[0].rested = REST - 1;
        assert_eq!(plan(&back, ROOMY), Plan::default());
        back[0].rested = REST;
        assert_eq!(plan(&back, ROOMY).promote, [1]);
    }

    #[test]
    fn over_the_most_the_coldest_come_off() {
        let seen = [seen(1, 500, true), seen(2, 100, true), seen(3, 300, true)];
        let over = Limits { most: WINDOW, on_card: 3 * WINDOW, free: 0, at_once: 8 };
        assert_eq!(plan(&seen, over), Plan { promote: vec![], demote: vec![2, 3], waiting: 0 });
    }

    /// A recorded trace of asks (frame, window, offset, bytes) played twice,
    /// and in another order of the windows, gives the same decisions; and
    /// played on, the windows settle: none changes places round after round.
    #[test]
    fn a_recorded_trace_gives_the_same_moves_each_time() {
        // Eight windows; the card takes three. Windows 0-2 are read much in
        // the first half, 5-7 in the second; 3 and 4 a little all the time.
        let trace: Vec<(u32, u64, u64, u64)> = (1..=4000u32)
            .flat_map(|frame| {
                let early = frame <= 2000;
                (0..8u64).filter_map(move |w| {
                    let hot = if early { w <= 2 } else { w >= 5 };
                    let bytes = if hot { (w + 2) * (WINDOW / 16) } else if w == 3 || w == 4 { WINDOW / 64 } else { return None };
                    Some((frame, w, (u64::from(frame) * 4096 * (w + 1)) % (WINDOW / 8), bytes))
                })
            })
            .collect();
        let play = |order: &[u64]| {
            let heats: Vec<Heat> = (0..8).map(|_| Heat::default()).collect();
            let mut on_card = [false; 8];
            let mut moved = [0u32; 8];
            let mut log: Vec<(u32, Plan)> = Vec::new();
            let mut at = 0;
            for round in 1..=100u32 {
                let frame = round * 40;
                while at < trace.len() && trace[at].0 <= frame {
                    let (f, w, offset, bytes) = trace[at];
                    heats[w as usize].asked(f, WINDOW, offset, bytes);
                    at += 1;
                }
                let seen: Vec<Seen> = order
                    .iter()
                    .map(|&w| {
                        let (score, asks) = heats[w as usize].round(frame + 1, WINDOW, 40);
                        let rested = if moved[w as usize] == 0 { u32::MAX } else { round - moved[w as usize] };
                        Seen { id: w, bytes: WINDOW, score, asks, on_card: on_card[w as usize], movable: true, rested }
                    })
                    .collect();
                let on: u64 = on_card.iter().filter(|c| **c).count() as u64 * WINDOW;
                let plan = plan(&seen, Limits { most: 3 * WINDOW, on_card: on, free: 1 << 30, at_once: 2 });
                for (ids, to) in [(&plan.demote, false), (&plan.promote, true)] {
                    for &w in ids {
                        on_card[w as usize] = to;
                        moved[w as usize] = round;
                    }
                }
                if plan != Plan::default() {
                    log.push((round, plan));
                }
            }
            (log, on_card)
        };
        let (log, on_card) = play(&[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(play(&[0, 1, 2, 3, 4, 5, 6, 7]).0, log);
        assert_eq!(play(&[7, 3, 0, 5, 1, 6, 2, 4]).0, log);
        // The first half's three went up first, the second half's hold the card at the end.
        let first: Vec<u64> = log.iter().take(2).flat_map(|(_, p)| p.promote.iter().copied()).collect();
        assert_eq!(first, [2, 1, 0]);
        assert_eq!(on_card, [false, false, false, false, false, true, true, true]);
        // Each window moved at most there and back, and once more for those that returned: no bouncing.
        for w in 0..8u64 {
            let moves = log.iter().filter(|(_, p)| p.promote.contains(&w) || p.demote.contains(&w)).count();
            assert!(moves <= 2, "window {w} moved {moves} times: {log:?}");
        }
        // Nothing moves any more once the scores have settled.
        assert!(log.last().unwrap().0 < 90, "{log:?}");
    }
}
