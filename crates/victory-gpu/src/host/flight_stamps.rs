//! Diagnostics: where a flight's time goes, by the card's own timestamps
//! (`VICTORY_FLIGHT_STAMPS`: on in diagnostics builds; `0` off, `coarse` fewer
//! stamps; a switch of `VICTORY_AB` by that name too). After the submission
//! line a title's signal waits ~20 ms for the card to have run the flight
//! ahead of it (run 91), while the title's lists take 3-5 ms of card time a
//! frame. Here each flight (a submission sent ahead, [`late`]) gets lists of
//! one timestamp each: ahead of and behind the sending up to copies in the
//! card's memory (`Host::card_before`, a call of its own), and ahead of the
//! submission's lists, wherever what runs changes from one kind to another
//! (ours, the preludes, the title's, native DXR, the compare), and behind
//! them. A thread of its own waits on the host's fence for each flight in
//! turn and notes when it saw it done; the card's ticks go to the PC's
//! counter by the queue's calibration. Every 5 s (the census line) a line
//! says, per flight: from being sent to the card beginning it (behind the
//! flights before it, or with the card free of them), the card's time in it
//! by kind, and from its end to being seen done.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use windows::core::Interface;

use super::*;

/// Flights stamped at once (some forty a frame; they come back within a
/// frame or two).
const FLIGHTS: usize = 96;
/// Stamps a flight at most: two around the sending up, the rest around its
/// lists. A change of kind past them is not stamped ([`MIXED`]).
const SLOTS: usize = 40;

/// What ran between two stamps.
const SYNC: u8 = 0;
const BETWEEN: u8 = 1;
const OWN: u8 = 2;
const PRELUDE: u8 = 3;
const TITLE: u8 = 4;
const DXR: u8 = 5;
const CHECK: u8 = 6;
const OTHER: u8 = 7;
const MIXED: u8 = 8;
/// With `coarse`: the title's lists with their preludes and native DXR.
const LISTS: u8 = 9;
const KINDS: usize = 10;

const NAMES: [&str; KINDS] = [
    "sending up to copies in the card's memory and hashing what went up (card_before's list)",
    "between that list and the submission's lists (other work on the queue, or the card waiting for us to send them)",
    "our steps on the card (card_steps)",
    "preludes (texture states, depth twins, texture copies)",
    "the title's lists",
    "native DXR builds and copies",
    "the compare of what shaders may have written (hash passes behind the lists)",
    "other lists of ours",
    "kinds together past the last stamp",
    "the title's lists with their preludes and native DXR (coarse)",
];

/// Our own work: everything but the title's lists and the waiting between.
fn ours(kind: usize) -> bool {
    !matches!(kind as u8, TITLE | LISTS | BETWEEN)
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    Kinds,
    Coarse,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    let asked = *MODE.get_or_init(|| match std::env::var("VICTORY_FLIGHT_STAMPS").as_deref() {
        Ok("0") => Mode::Off,
        Ok("coarse") => Mode::Coarse,
        _ => Mode::Kinds,
    });
    // (Changed while the title runs by `VICTORY_AB`, to see what the stamps
    // cost.)
    match crate::ab::pick("VICTORY_FLIGHT_STAMPS") {
        Some(false) => Mode::Off,
        Some(true) if asked == Mode::Off => Mode::Kinds,
        _ => asked,
    }
}

/// The lists of one timestamp each, made once.
struct Made {
    /// Flight `f`'s stamp `s` at `f * SLOTS + s`.
    lists: Vec<ID3D12CommandList>,
    /// The mapping of what they write, a tick count each.
    back: usize,
    /// The card's ticks a second.
    frequency: u64,
    _kept: (ID3D12CommandAllocator, ID3D12QueryHeap, ID3D12Resource),
}

// SAFETY: free-threaded objects, and a mapping the card writes and we read.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

static MADE: OnceLock<Option<Made>> = OnceLock::new();

fn made() -> Option<&'static Made> {
    MADE.get_or_init(|| {
        let host = host()?;
        host.make_flight_stamps()
            .inspect_err(|e| tracing::warn!(error = %e, "no stamps of flights on the card"))
            .ok()
    })
    .as_ref()
}

/// One flight's stamps, as they are placed.
#[derive(Clone, Copy)]
struct Entry {
    busy: bool,
    /// The PC's counter when the sending up went to the queue (0: none).
    sync_sent: u64,
    /// When the submission's lists went to the queue.
    sent: u64,
    /// The host fence's value behind it (0: not sent yet).
    fence: u64,
    /// Stamps placed.
    used: usize,
    /// What ran from stamp `s` to stamp `s + 1`.
    kinds: [u8; SLOTS],
}

const FREE: Entry = Entry {
    busy: false,
    sync_sent: 0,
    sent: 0,
    fence: 0,
    used: 0,
    kinds: [OTHER; SLOTS],
};

struct Ring {
    entries: [Entry; FLIGHTS],
    next: usize,
    /// Sent and not yet seen done, in order.
    pending: VecDeque<usize>,
    /// Flights not stamped: the next entry was still out.
    skipped: u64,
    /// Seen done with a stamp the card did not write.
    unread: u64,
    /// Sent with none of its lists stamped (the kinds of its lists were not
    /// noted: [`begin`] came after [`kinds`]).
    unstamped: u64,
    took: Vec<Took>,
}

static RING: Mutex<Ring> = Mutex::new(Ring {
    entries: [FREE; FLIGHTS],
    next: 0,
    pending: VecDeque::new(),
    skipped: 0,
    unread: 0,
    unstamped: 0,
    took: Vec::new(),
});
static PENDING: Condvar = Condvar::new();

fn ring() -> std::sync::MutexGuard<'static, Ring> {
    RING.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// The entry of the flight the submitting thread is preparing.
    static CURRENT: Cell<Option<usize>> = const { Cell::new(None) };
}

/// A flight is being prepared (`Host::submit`, sent ahead): its stamps are
/// taken, if they are on and an entry is free.
pub(super) fn begin() {
    // (One left by a submission that never went out is let go.)
    if let Some(stale) = CURRENT.take() {
        ring().entries[stale] = FREE;
    }
    if mode() == Mode::Off {
        return;
    }
    let Some(made) = made() else {
        return;
    };
    let mut ring = ring();
    let at = ring.next;
    if ring.entries[at].busy {
        ring.skipped += 1;
        return;
    }
    ring.next = (at + 1) % FLIGHTS;
    ring.entries[at] = Entry { busy: true, ..FREE };
    // SAFETY: the mapping holds `FLIGHTS * SLOTS` tick counts; this entry's
    // last flight was seen done.
    unsafe { std::ptr::write_bytes((made.back as *mut u64).add(at * SLOTS), 0, SLOTS) };
    CURRENT.set(Some(at));
}

/// The stamps around the list that sends up to copies in the card's memory
/// (`Host::card_before`), in the same call; the counter is read now.
pub(super) fn around_sync() -> Option<[ID3D12CommandList; 2]> {
    let at = CURRENT.get()?;
    let made = made()?;
    let mut ring = ring();
    let entry = &mut ring.entries[at];
    if entry.used != 0 {
        return None;
    }
    entry.used = 2;
    entry.kinds[0] = SYNC;
    entry.kinds[1] = BETWEEN;
    entry.sync_sent = crate::timeline::ticks();
    Some([made.lists[at * SLOTS].clone(), made.lists[at * SLOTS + 1].clone()])
}

/// The kind of each of the submission's lists so far (ours first, then each
/// run's prelude, if it has one, and its list), by the list: native DXR's
/// are put in among them afterwards.
pub(super) fn kinds(lists: &[Option<ID3D12CommandList>], firsts: &[usize], own: bool) -> Option<Vec<(usize, u8)>> {
    CURRENT.get()?;
    let raw = |l: &Option<ID3D12CommandList>| l.as_ref().map_or(0, |l| l.as_raw() as usize);
    let mut kinds = Vec::with_capacity(lists.len());
    for (i, &first) in firsts.iter().enumerate() {
        let end = firsts.get(i + 1).copied().unwrap_or(lists.len()).min(lists.len());
        for (j, list) in lists.iter().enumerate().take(end).skip(first) {
            let kind = match (own && i == 0, j + 1 == end) {
                (true, _) => OWN,
                (false, true) => TITLE,
                (false, false) => PRELUDE,
            };
            kinds.push((raw(list), kind));
        }
    }
    Some(kinds)
}

/// Where stamps go among lists of these kinds, after `base` placed: one
/// ahead of the first, one wherever the kind changes while there are
/// stamps to spare, one behind the last. Whether one goes ahead of each,
/// the kind of each stretch between stamps, and the stamps in all.
fn placing(kinds: &[u8], base: usize) -> (Vec<bool>, Vec<u8>, usize) {
    let mut ahead = Vec::with_capacity(kinds.len());
    let mut stretches = Vec::new();
    let mut used = base;
    for &kind in kinds {
        let stamp = match stretches.last() {
            None => true,
            // (The last stamp is kept for behind them all.)
            Some(&last) => last != kind && last != MIXED && used + 1 < SLOTS,
        };
        if stamp {
            stretches.push(kind);
            used += 1;
        } else if let Some(last) = stretches.last_mut()
            && *last != kind
        {
            *last = MIXED;
        }
        ahead.push(stamp);
    }
    (ahead, stretches, used + usize::from(!kinds.is_empty()))
}

/// The stamps go in among the submission's lists, by the kinds noted with
/// [`kinds`] (any other is native DXR's, or the compare, `check`); `firsts`
/// (where each run's lists start) moves with them, a stamp ahead of a run
/// going with it.
pub(super) fn interleave(
    lists: &mut Vec<Option<ID3D12CommandList>>,
    firsts: &mut [usize],
    kinds: Option<Vec<(usize, u8)>>,
    check: Option<&ID3D12CommandList>,
) {
    let (Some(at), Some(kinds), Some(made)) = (CURRENT.get(), kinds, made()) else {
        return;
    };
    if lists.is_empty() {
        return;
    }
    let check = check.map_or(0, |c| c.as_raw() as usize);
    let coarse = mode() == Mode::Coarse;
    let of: Vec<u8> = lists
        .iter()
        .map(|l| {
            let raw = l.as_ref().map_or(0, |l| l.as_raw() as usize);
            let kind = match kinds.iter().find(|k| k.0 == raw) {
                Some(&(_, kind)) => kind,
                None if raw != 0 && raw == check => CHECK,
                None if raw != 0 => DXR,
                None => OTHER,
            };
            match kind {
                PRELUDE | TITLE | DXR if coarse => LISTS,
                kind => kind,
            }
        })
        .collect();
    let mut ring = ring();
    let entry = &mut ring.entries[at];
    let base = entry.used;
    let (ahead, stretches, used) = placing(&of, base);
    let stamp = |s: usize| Some(made.lists[at * SLOTS + s].clone());
    let mut out = Vec::with_capacity(lists.len() + stretches.len() + 1);
    let mut moved = Vec::with_capacity(lists.len());
    let mut slot = base;
    for (list, ahead) in lists.drain(..).zip(ahead) {
        moved.push(out.len());
        if ahead {
            out.push(stamp(slot));
            slot += 1;
        }
        out.push(list);
    }
    out.push(stamp(slot));
    entry.kinds[base..base + stretches.len()].copy_from_slice(&stretches);
    entry.used = used;
    for first in firsts.iter_mut() {
        *first = moved.get(*first).copied().unwrap_or(out.len());
    }
    *lists = out;
}

/// The flight went to the queue at `at` (the PC's counter), and the host's
/// fence is given `fence` behind it.
pub(super) fn sent(fence: u64, at: u64) {
    let Some(entry) = CURRENT.take() else {
        return;
    };
    {
        let mut ring = ring();
        let e = &mut ring.entries[entry];
        // (Nothing of the submission's own was stamped.)
        if e.used < 2 || (e.sync_sent != 0 && e.used < 4) {
            *e = FREE;
            ring.unstamped += 1;
            if ring.unstamped == 1 {
                tracing::warn!("a flight went to the card without stamps among its lists (VICTORY_FLIGHT_STAMPS)");
            }
            return;
        }
        e.sent = at;
        e.fence = fence;
        ring.pending.push_back(entry);
    }
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-flight-stamps".into()).spawn(watch) {
            tracing::warn!(error = %e, "no thread to read the stamps of flights");
        }
    });
    PENDING.notify_one();
}

/// One flight seen done, in microseconds.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Took {
    /// From being sent to the card beginning it.
    queued: u32,
    /// Of that, while the card was still on the flight before it.
    behind: u32,
    /// From the card beginning it to its end.
    card: u32,
    /// The card's time in it by kind.
    by: [u32; KINDS],
    /// From its end to a thread of ours seeing the fence there.
    seen: u32,
    /// The card had nothing of the flights before it between their end and
    /// this one's beginning.
    idle: u32,
    /// Flights before it that the card had not ended when it was sent.
    ahead: u8,
}

/// A flight's times on the PC's counter (stamps already turned to it, in
/// order), with the ends of the flights before it, latest last.
fn took(sent: f64, stamps: &[f64], kinds: &[u8], seen: f64, ends: &VecDeque<f64>, per_us: f64) -> Took {
    let us = |from: f64, to: f64| ((to - from).max(0.0) / per_us).min(f64::from(u32::MAX - 1)) as u32;
    let (began, ended) = (stamps[0], stamps[stamps.len() - 1]);
    let before = ends.back().copied().unwrap_or(f64::MIN);
    let mut by = [0u32; KINDS];
    for (s, pair) in stamps.windows(2).enumerate() {
        by[kinds[s] as usize] += us(pair[0], pair[1]);
    }
    Took {
        queued: us(sent, began),
        behind: us(sent, before.min(began)),
        card: us(began, ended),
        by,
        seen: us(ended, seen),
        idle: if before == f64::MIN { 0 } else { us(before, began) },
        ahead: ends.iter().filter(|&&end| end > sent).count().min(255) as u8,
    }
}

/// The thread that waits on the host's fence for each stamped flight in
/// turn and reads its stamps.
fn watch() {
    crate::cores::keep_on_fast_cores("victory-flight-stamps");
    let (Some(host), Some(made)) = (host(), made()) else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event to see flights done");
        return;
    };
    let mut pc_frequency = 0i64;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut pc_frequency) };
    let pc_frequency = pc_frequency.max(1) as f64;
    // The PC's counter ticks per card tick, and per microsecond.
    let rate = pc_frequency / made.frequency.max(1) as f64;
    let per_us = pc_frequency / 1e6;
    let mut calibrated: Option<(u64, u64, std::time::Instant)> = None;
    let mut ends: VecDeque<f64> = VecDeque::new();
    loop {
        let fence = {
            let mut ring = ring();
            loop {
                if let Some(&first) = ring.pending.front() {
                    break ring.entries[first].fence;
                }
                ring = PENDING.wait(ring).unwrap_or_else(|e| e.into_inner());
            }
        };
        // SAFETY: the host's fence and this thread's event.
        unsafe {
            if host.fence.GetCompletedValue() < fence {
                if host.fence.SetEventOnCompletion(fence, event).is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    continue;
                }
                WaitForSingleObject(event, 200);
            }
        }
        let seen = crate::timeline::ticks() as f64;
        // SAFETY: a plain query.
        let done = unsafe { host.fence.GetCompletedValue() };
        if calibrated.is_none_or(|c| c.2.elapsed() > std::time::Duration::from_secs(1)) {
            let (mut card, mut pc) = (0, 0);
            // SAFETY: plain queries.
            if unsafe { host.queue.GetClockCalibration(&mut card, &mut pc) }.is_ok() {
                calibrated = Some((card, pc, std::time::Instant::now()));
            }
        }
        let Some((card0, pc0, _)) = calibrated else {
            continue;
        };
        let place = |ticks: u64| pc0 as f64 + (ticks as f64 - card0 as f64) * rate;
        loop {
            let e = {
                let mut ring = ring();
                match ring.pending.front() {
                    Some(&first) if ring.entries[first].fence <= done => {
                        ring.pending.pop_front();
                        (first, ring.entries[first])
                    }
                    _ => break,
                }
            };
            let (at, entry) = e;
            // SAFETY: inside the mapping; the card wrote these before the
            // fence's value behind them.
            let stamps: Vec<u64> =
                (0..entry.used).map(|s| unsafe { (made.back as *const u64).add(at * SLOTS + s).read_volatile() }).collect();
            let mut ring = ring();
            ring.entries[at] = FREE;
            if stamps.contains(&0) || stamps.windows(2).any(|w| w[1] < w[0]) {
                ring.unread += 1;
                continue;
            }
            let stamps: Vec<f64> = stamps.into_iter().map(place).collect();
            let sent = if entry.sync_sent != 0 { entry.sync_sent } else { entry.sent } as f64;
            let t = took(sent, &stamps, &entry.kinds, seen, &ends, per_us);
            if ring.took.len() < 65536 {
                ring.took.push(t);
            }
            drop(ring);
            ends.push_back(stamps[stamps.len() - 1]);
            if ends.len() > 16 {
                ends.pop_front();
            }
        }
    }
}

fn summary(mut v: Vec<u32>) -> (f64, String) {
    if v.is_empty() {
        return (0.0, "none".into());
    }
    v.sort_unstable();
    let at = |q: f64| f64::from(v[((v.len() - 1) as f64 * q) as usize]) / 1000.0;
    let mean = v.iter().map(|&t| f64::from(t)).sum::<f64>() / v.len() as f64 / 1000.0;
    (mean, format!("mean {mean:.2} ms, median {:.2}, p90 {:.2}", at(0.5), at(0.9)))
}

/// The lines over the last `frames` frames (from the census line, every 5 s).
pub(crate) fn line(frames: f64) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let ms_a_frame = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        let passed = last.replace(now).map(|l| (now - l).as_secs_f64() * 1000.0 / frames);
        passed.unwrap_or(0.0)
    };
    let (took, skipped, unread, unstamped) = {
        let mut ring = ring();
        let took = std::mem::take(&mut ring.took);
        (took, std::mem::take(&mut ring.skipped), std::mem::take(&mut ring.unread), std::mem::take(&mut ring.unstamped))
    };
    if took.is_empty() {
        if skipped + unread + unstamped > 0 {
            tracing::info!(
                "flights on the card (VICTORY_FLIGHT_STAMPS): none read back; {skipped} left out (entries out), {unread} unread,                  {unstamped} sent without stamps among their lists"
            );
        }
        return;
    }
    let n = took.len() as f64;
    let field = |f: fn(&Took) -> u32| took.iter().map(f).collect::<Vec<u32>>();
    let a_frame = |v: &[u32]| v.iter().map(|&t| f64::from(t)).sum::<f64>() / 1000.0 / frames;
    let all: Vec<u32> = took.iter().map(|t| t.queued + t.card + t.seen).collect();
    let queued = field(|t| t.queued);
    let behind = field(|t| t.behind);
    let free = field(|t| t.queued - t.behind.min(t.queued));
    let card = field(|t| t.card);
    let title = field(|t| t.by[TITLE as usize] + t.by[LISTS as usize]);
    let our = field(|t| (0..KINDS).filter(|&k| ours(k)).map(|k| t.by[k]).sum());
    let between = field(|t| t.by[BETWEEN as usize]);
    let seen = field(|t| t.seen);
    let idle = field(|t| t.idle);
    let ahead = took.iter().map(|t| f64::from(t.ahead)).sum::<f64>() / n;
    let sent_busy = took.iter().filter(|t| t.ahead > 0).count() as f64 / n * 100.0;
    let (all_mean, all_s) = summary(all);
    let parts = [
        ("queued behind the flights before it", summary(behind.clone())),
        ("waiting to begin with the card done with the flights before it", summary(free.clone())),
        ("the title's lists", summary(title.clone())),
        ("our own work in it", summary(our.clone())),
        ("between our sending up and its lists", summary(between.clone())),
        ("from its end to being seen done", summary(seen.clone())),
    ];
    let (most, (most_mean, _)) = parts.iter().max_by(|a, b| a.1.0.total_cmp(&b.1.0)).map(|p| (p.0, p.1.clone())).unwrap_or(("", (0.0, String::new())));
    let share = if all_mean > 0.0 { most_mean / all_mean * 100.0 } else { 0.0 };
    // Of our own work, the kind with the most of the card's time.
    let our_most = (0..KINDS)
        .filter(|&k| ours(k))
        .map(|k| (k, took.iter().map(|t| u64::from(t.by[k])).sum::<u64>()))
        .max_by_key(|k| k.1)
        .filter(|k| k.1 > 0)
        .map_or("none", |k| NAMES[k.0]);
    tracing::info!(
        "flights on the card (VICTORY_FLIGHT_STAMPS): {:.1} a frame stamped ({skipped} left out, {unread} unread, {unstamped} without stamps); from sent to seen done {all_s}; \
         the most of it: {most} ({share:.0} % of the mean); sent to begun {} (behind the flights before it {}, with the card done with them {}); \
         on the card {} (the title's lists {}, our own work {}, the most of it {our_most}; between our sending up and the lists {}); \
         end to seen done {}; sent with {ahead:.1} flights before it not ended ({sent_busy:.0} % of flights; behind them, what holds \
         it is their time on the card, by kind in the next line)",
        n / frames,
        summary(queued.clone()).1,
        parts[0].1.1,
        parts[1].1.1,
        summary(card.clone()).1,
        parts[2].1.1,
        parts[3].1.1,
        parts[4].1.1,
        parts[5].1.1,
    );
    let by: String = (0..KINDS)
        .filter_map(|k| {
            let v = field_k(&took, k);
            let sum = a_frame(&v);
            (sum > 0.0).then(|| format!(" {}: {sum:.2} ms ({:.3} a flight);", NAMES[k], sum * frames / n))
        })
        .collect();
    tracing::info!(
        "flights on the card per frame ({ms_a_frame:.1} ms a frame): the card in them {:.1} ms, from one's end to the next one's beginning (other work on the queue, or none) {:.1} ms; \
         sent to begun {:.1} ms (behind flights before {:.1}), end to seen {:.1} ms; the card's time by kind:{by}",
        a_frame(&card),
        a_frame(&idle),
        a_frame(&queued),
        a_frame(&behind),
        a_frame(&seen),
    );
}

fn field_k(took: &[Took], k: usize) -> Vec<u32> {
    took.iter().map(|t| t.by[k]).collect()
}

impl Host {
    fn make_flight_stamps(&self) -> windows::core::Result<Made> {
        let count = FLIGHTS * SLOTS;
        let Some((buffer, back)) = self.shared_buffer(8 * count as u64) else {
            return Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY));
        };
        // SAFETY: plain object creation; a fresh mapping of that size.
        unsafe {
            std::ptr::write_bytes(back, 0, 8 * count);
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: count as u32,
                    NodeMask: 0,
                },
                &mut heap,
            )?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let mut lists = Vec::with_capacity(count);
            for at in 0..count as u32 {
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at);
                list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, at, 1, &buffer, u64::from(at) * 8);
                list.Close()?;
                lists.push(list.cast()?);
            }
            Ok(Made {
                lists,
                back: back as usize,
                frequency: self.queue.GetTimestampFrequency()?,
                _kept: (allocator, heap, buffer),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stamp ahead of the first list, at each change of kind, and behind
    /// the last; past the stamps there are, the stretch is of kinds
    /// together.
    #[test]
    fn stamps_go_where_the_kind_changes() {
        let (ahead, stretches, used) = placing(&[OWN, PRELUDE, TITLE, PRELUDE, TITLE, TITLE, DXR, CHECK], 2);
        assert_eq!(ahead, [true, true, true, true, true, false, true, true]);
        assert_eq!(stretches, [OWN, PRELUDE, TITLE, PRELUDE, TITLE, DXR, CHECK]);
        assert_eq!(used, 2 + 7 + 1);
        // Nothing: no stamps.
        assert_eq!(placing(&[], 0), (vec![], vec![], 0));
        // Too many changes: the last stretch takes the rest.
        let kinds: Vec<u8> = (0..2 * SLOTS).map(|i| if i % 2 == 0 { PRELUDE } else { TITLE }).collect();
        let (ahead, stretches, used) = placing(&kinds, 0);
        assert_eq!(used, SLOTS);
        assert_eq!(ahead.iter().filter(|&&a| a).count(), SLOTS - 1);
        assert_eq!(stretches.last(), Some(&MIXED));
        assert!(stretches[..SLOTS - 2].iter().all(|&k| k == PRELUDE || k == TITLE));
    }

    /// A flight's parts: behind the one before, then the card free of it,
    /// its time by kind, and the end to being seen.
    #[test]
    fn a_flights_times_add_up() {
        // The PC's counter in microseconds.
        let ends: VecDeque<f64> = [80.0, 150.0].into_iter().collect();
        let t = took(100.0, &[170.0, 175.0, 200.0, 260.0], &[OWN, TITLE, CHECK], 262.0, &ends, 1.0);
        assert_eq!((t.queued, t.behind, t.card, t.seen, t.idle, t.ahead), (70, 50, 90, 2, 20, 1));
        assert_eq!((t.by[OWN as usize], t.by[TITLE as usize], t.by[CHECK as usize]), (5, 25, 60));
        // Sent to a card done with everything before.
        let t = took(200.0, &[210.0, 220.0], &[TITLE], 221.0, &ends, 1.0);
        assert_eq!((t.queued, t.behind, t.idle, t.ahead), (10, 0, 60, 0));
        // The first: nothing before it.
        let t = took(200.0, &[210.0, 220.0], &[TITLE], 221.0, &VecDeque::new(), 1.0);
        assert_eq!((t.queued, t.behind, t.idle), (10, 0, 0));
    }

    /// `Host::submit` begins a flight's stamps before it notes the kinds of
    /// its lists, and those before the sending up and the stamps among the
    /// lists: noted first, nothing was ever stamped (run of 001045).
    #[test]
    fn submit_begins_the_stamps_before_noting_the_lists() {
        let host = include_str!("../host.rs");
        let at = |call: &str| host.find(call).unwrap_or_else(|| panic!("{call} not in host.rs"));
        let begun = at("flight_stamps::begin()");
        let noted = at("flight_stamps::kinds(");
        let card = at("let card = self.card_before(");
        let among = at("flight_stamps::interleave(");
        let sent = at("flight_stamps::sent(");
        assert!(begun < noted && noted < card && card < among && among < sent);
    }

    /// On the card: a flight of one list, stamped, sent and seen done, comes
    /// back with its times on the PC's counter in order.
    #[test]
    fn a_flight_comes_back_from_the_card() {
        let Some(host) = host() else {
            return;
        };
        if made().is_none() || mode() == Mode::Off {
            return;
        }
        // SAFETY: plain object creation; an empty closed list.
        let list: ID3D12CommandList = unsafe {
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.Close().unwrap();
            std::mem::forget(allocator);
            list.cast().unwrap()
        };
        let before = ring().took.len();
        // In `Host::submit`'s order: begun, the kinds of its lists noted,
        // the sending up (`card_before`) sent on its own, the stamps put in
        // among the lists, sent.
        begin();
        let mut lists = vec![Some(list.clone())];
        let mut firsts = vec![0];
        let kinds = kinds(&lists, &firsts, false);
        assert!(kinds.is_some(), "the kinds are noted once begun");
        let [front, behind] = around_sync().expect("stamps around the sending up");
        interleave(&mut lists, &mut firsts, kinds, None);
        assert_eq!((lists.len(), firsts[0]), (3, 0));
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            *submitted += 1;
            let at = crate::timeline::ticks();
            // SAFETY: closed lists; the fence is the host's, under its lock.
            unsafe {
                host.queue.ExecuteCommandLists(&[Some(front), Some(list), Some(behind)]);
                host.queue.ExecuteCommandLists(&lists);
                host.queue.Signal(&host.fence, *submitted).unwrap();
            }
            sent(*submitted, at);
        }
        let waiting = std::time::Instant::now();
        while ring().took.len() == before && waiting.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let ring = ring();
        let t = ring.took.last().copied().expect("seen done");
        // (Begun and seen within a second, and the card's clock agrees with
        // the PC's to some tens of microseconds.)
        assert!(t.queued < 1_000_000 && t.card < 1_000_000 && t.seen < 1_000_000, "{t:?}");
        // (Each stretch is rounded down to a microsecond.)
        let stretches = t.by[SYNC as usize] + t.by[BETWEEN as usize] + t.by[TITLE as usize];
        assert!(stretches <= t.card && t.card <= stretches + 3, "{t:?}");
        assert!(t.by[SYNC as usize] > 0 && t.by[TITLE as usize] > 0, "{t:?}");
    }
}
