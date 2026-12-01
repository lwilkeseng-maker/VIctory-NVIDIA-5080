//! Tests of `VICTORY_WRITES_APART` (what a submission refreshed ahead of its
//! steps stays refreshed across a title write elsewhere, `Batch`) and of
//! `VICTORY_REFRESHED_APART` (the same while a list is recorded, `Deferred`):
//! against the way before, byte for byte, over write-watched memory, guarded
//! views and pages the title shows at two addresses; and what they save, at
//! the counts of a frame outdoors.
//!
//! A submission here is what `Host::submit` does with its lists' steps, by
//! hand (a list needs the host's device): the lists' recording
//! (`Deferred::refresh_due`, `Deferred::title_written_at`), the one asking,
//! every copy's span refreshed in front (`Batch::refresh_front`), then the
//! steps in their order as `HostList::run_deferred` does them, and the last
//! flush.

use super::refresh_tests::one_submission;
use super::{Apart, Batch, Deferred, REFRESHED_APART_TEST, WRITES_APART_TEST, continues, copy_mapped};
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE, VirtualAlloc,
};

const PAGE: usize = 64 << 10;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}

/// Plain memory of ours (a copy's bytes, a copy's source).
fn memory(len: usize) -> usize {
    // SAFETY: a plain allocation.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(at, 0);
    at
}

/// Write-watched title memory (never given back).
fn watched(len: usize) -> usize {
    // SAFETY: a plain allocation.
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
    assert_ne!(at, 0);
    at
}

/// A section of `len` bytes, as the runtime tells of one.
fn section(len: usize) -> usize {
    // SAFETY: a section of our own.
    let section = unsafe { CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null()) } as usize;
    assert_ne!(section, 0);
    crate::title_memory_section(section, len as u64, true);
    section
}

/// A view of all of `section`, as the runtime tells of one (never unmapped).
fn view(section: usize, len: usize) -> usize {
    // SAFETY: a view of a section of our own.
    let at = unsafe { MapViewOfFile(section as _, FILE_MAP_WRITE, 0, 0, len) }.Value as usize;
    assert_ne!(at, 0);
    crate::title_memory_remapped(at, len);
    crate::title_memory_view(at, len, section, 0);
    at
}

/// Title memory of one way of doing it, and the copies of it: the same
/// places, copies and bytes in every way's.
struct World {
    /// `VICTORY_REFRESHED_APART`, `VICTORY_WRITES_APART`.
    on: (bool, bool),
    /// Title memory by number: (address, bytes). The last is a copy's source
    /// only (upload memory).
    regions: Vec<(usize, usize)>,
    /// (the copy, its bytes, the title address, the bytes' count)
    copies: Vec<(Arc<Shadow>, usize, usize, usize)>,
    /// Summed over the submissions: refresh steps recorded, [`Batch::asked`].
    steps: u64,
    asked: [u64; 5],
}

/// The places of a world: write-watched memory, a view, two views of one
/// section (a page shown twice), upload memory.
const LENS: [usize; 5] = [40 * PAGE, 40 * PAGE, 8 * PAGE, 8 * PAGE, 8 * PAGE];
/// The number of the upload memory in [`World::regions`].
const UPLOAD: usize = 4;

impl World {
    fn new(on: (bool, bool), spec: &[(usize, usize, usize)]) -> World {
        let twice = section(LENS[2]);
        let regions = vec![
            (watched(LENS[0]), LENS[0]),
            (view(section(LENS[1]), LENS[1]), LENS[1]),
            (view(twice, LENS[2]), LENS[2]),
            (view(twice, LENS[3]), LENS[3]),
            (memory(LENS[4]), LENS[4]),
        ];
        for (n, &(at, len)) in regions.iter().enumerate() {
            // SAFETY: memory of the test's own.
            unsafe { std::ptr::write_bytes(at as *mut u8, 7 + n as u8, len) };
        }
        let copies = spec
            .iter()
            .map(|&(region, off, len)| {
                let (at, data) = (regions[region].0 + off, memory(len));
                (Shadow::unbacked(at as u64, data as *mut u8, len as u64, false), data, at, len)
            })
            .collect();
        World { on, regions, copies, steps: 0, asked: [0; 5] }
    }

    fn at(&self, place: (usize, usize)) -> usize {
        self.regions[place.0].0 + place.1
    }

    fn held(&self, i: usize) -> &[u8] {
        let (_, data, _, len) = self.copies[i];
        // SAFETY: the copy's own bytes; nothing refreshes while they are read.
        unsafe { std::slice::from_raw_parts(data as *const u8, len) }
    }

    fn title(&self, i: usize) -> &[u8] {
        let (_, _, at, len) = self.copies[i];
        // SAFETY: title memory of the test's own.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) }
    }

    /// The title's own writes: (place, bytes).
    fn write(&self, writes: &[((usize, usize), Vec<u8>)]) {
        for (place, bytes) in writes {
            let at = self.at(*place);
            for (i, &b) in bytes.iter().enumerate() {
                // SAFETY: inside the region; a write to a guarded block
                // faults and is opened, as the title's are.
                unsafe { ((at + i) as *mut u8).write_volatile(b) };
            }
        }
    }
}

/// What a list asks for, by place in a [`World`].
#[derive(Clone)]
enum Op {
    /// A refresh of the copy of that number: all of it, or its first half.
    Refresh(usize, bool),
    /// A copy of the title's: to, from, bytes.
    Copy((usize, usize), (usize, usize), usize),
    /// Work of ours that writes title memory somewhere: a byte there.
    Run((usize, usize), u8),
}

/// A step as a list holds it.
enum Step {
    Refresh(usize, usize, usize),
    Copy(usize, usize, usize),
    Run(usize, u8),
}

/// The lists recorded and submitted in `world`, its switches set for this
/// thread; `between`: what the title writes while the submission is prepared
/// (after its refreshes in front). Returns the time of the recording and of
/// the preparing.
fn submit(world: &mut World, lists: &[Vec<Op>], between: &[((usize, usize), Vec<u8>)]) -> [std::time::Duration; 2] {
    let _one = one_submission();
    REFRESHED_APART_TEST.set(Some(world.on.0));
    WRITES_APART_TEST.set(Some(world.on.1));
    // The recording (`HostList::defer_refresh`, `defer_copy`, `defer`).
    let recording = std::time::Instant::now();
    let mut steps: Vec<Step> = Vec::new();
    for list in lists {
        let mut deferred = Deferred::default();
        let first = steps.len();
        for op in list {
            match *op {
                Op::Refresh(i, half) => {
                    let (copy, _, at, len) = &world.copies[i];
                    let len = if half { (*len / 2).max(1) } else { *len };
                    if deferred.refresh_due(Arc::as_ptr(copy) as usize, *at, len) {
                        steps.push(Step::Refresh(i, *at, len));
                    }
                }
                Op::Copy(to, from, len) => {
                    let (dst, src) = (world.at(to), world.at(from));
                    if steps.len() > first
                        && let Some(Step::Copy(d, s, n)) = steps.last_mut()
                        && continues((*d, *s, *n), (dst, src, len))
                    {
                        *n += len;
                        if !deferred.apart.is_empty() {
                            deferred.title_written_at(dst, len);
                        }
                    } else {
                        steps.push(Step::Copy(dst, src, len));
                        deferred.title_written_at(dst, len);
                    }
                }
                Op::Run(place, byte) => {
                    steps.push(Step::Run(world.at(place), byte));
                    deferred.title_written();
                }
            }
        }
    }
    let recording = recording.elapsed();
    world.steps += steps.iter().filter(|step| matches!(step, Step::Refresh(..))).count() as u64;
    // The submission's one asking: per copy, the span of its refreshes.
    let mut spans: Vec<Option<(usize, usize)>> = vec![None; world.copies.len()];
    for step in &steps {
        if let Step::Refresh(i, at, len) = *step {
            let span = spans[i].get_or_insert((at, at + len));
            *span = (span.0.min(at), span.1.max(at + len));
        }
    }
    let ranges: Vec<(usize, usize)> =
        spans.iter().enumerate().filter_map(|(i, span)| span.filter(|_| world.copies[i].0.asked_ahead())).collect();
    crate::watch::ask_once(&ranges);
    let preparing = std::time::Instant::now();
    // The refreshes in front of the steps (`Batch::refresh_front`).
    let mut batch = Batch::default();
    batch.front = true;
    for (i, span) in spans.iter().enumerate() {
        let Some((from, to)) = *span else { continue };
        let copy = &world.copies[i].0;
        batch.ahead.insert(Arc::as_ptr(copy) as usize, (from, to));
        if !copy.nothing_new(from, to - from) {
            Batch::update(copy, from, to);
        }
    }
    world.write(between);
    // The steps (`HostList::run_deferred`).
    for step in &steps {
        match *step {
            Step::Refresh(i, at, len) => batch.add(&world.copies[i].0, at, len),
            Step::Copy(dst, src, len) => {
                batch.fill();
                batch.title_written_at(dst, len);
                copy_mapped(dst as *mut u8, src as *const u8, len, true);
                crate::watch::wrote(dst, len);
            }
            Step::Run(at, byte) => {
                batch.fill();
                batch.title_written();
                // SAFETY: title memory of the test's own.
                unsafe { (at as *mut u8).write_volatile(byte) };
                crate::watch::ask_once_end();
            }
        }
    }
    batch.fill();
    batch.flush();
    crate::watch::ask_once_end();
    let preparing = preparing.elapsed();
    for (sum, n) in world.asked.iter_mut().zip(batch.asked) {
        *sum += n;
    }
    REFRESHED_APART_TEST.set(None);
    WRITES_APART_TEST.set(None);
    [recording, preparing]
}

/// A copy of the title's between two places of a world, of `len` bytes or
/// fewer: half of them into the first two pages of the destination (a ring,
/// as the title's constants are), the others anywhere; out of upload memory
/// or out of other title memory.
fn a_copy(random: &mut Random, len: usize) -> Op {
    let to = if random.below(7) == 0 { 2 + random.below(2) } else { random.below(2) };
    let off = if random.below(2) == 0 { random.below(2 * PAGE - len) } else { random.below(LENS[to] - len) };
    // (Never out of the destination's own pages, nor out of their other view.)
    let from = match random.below(10) {
        0..7 => UPLOAD,
        _ if to == 0 => 1,
        _ => 0,
    };
    Op::Copy((to, off), (from, random.below(LENS[from] - len)), len)
}

/// A submission's lists: refreshes of the copies picked, with the title's
/// copies between them (some going on where the last ended), and now and
/// then work of ours that writes anywhere.
fn lists(random: &mut Random, copies: usize) -> Vec<Vec<Op>> {
    (0..1 + random.below(3))
        .map(|_| {
            let mut list = Vec::new();
            for _ in 0..20 + random.below(60) {
                match random.below(100) {
                    0..76 => {
                        // (Half of them of a dozen copies every list reads again and again.)
                        let copy = if random.below(2) == 0 { random.below(12) * 13 % copies } else { random.below(copies) };
                        list.push(Op::Refresh(copy, random.below(4) == 0));
                    }
                    76..99 => {
                        let len = if random.below(10) == 0 { PAGE / 2 + random.below(PAGE / 2) } else { 1 + random.below(3000) };
                        let copy = a_copy(random, len);
                        if random.below(4) == 0
                            && let Op::Copy(to, from, len) = copy
                        {
                            // One that goes on where this one ends.
                            let more = 1 + random.below(2000);
                            if to.1 + len + more <= LENS[to.0] && from.1 + len + more <= LENS[from.0] {
                                list.push(copy);
                                list.push(Op::Copy((to.0, to.1 + len), (from.0, from.1 + len), more));
                                continue;
                            }
                        }
                        list.push(copy);
                    }
                    // (In one submission in five or so.)
                    _ if random.below(4) == 0 => {
                        let region = random.below(4);
                        list.push(Op::Run((region, random.below(LENS[region])), random.below(256) as u8));
                    }
                    _ => list.push(Op::Refresh(random.below(copies), false)),
                }
            }
            list
        })
        .collect()
}

/// What the title writes of its memory (and of the upload memory): a few
/// bytes here and there, now and then a block on end.
fn title_writes(random: &mut Random, most: usize) -> Vec<((usize, usize), Vec<u8>)> {
    let mut writes: Vec<((usize, usize), Vec<u8>)> = (0..random.below(most))
        .map(|_| {
            let region = random.below(LENS.len());
            let bytes: Vec<u8> = (0..1 + random.below(48)).map(|_| random.below(256) as u8).collect();
            ((region, random.below(LENS[region] - 64)), bytes)
        })
        .collect();
    if random.below(6) == 0 {
        let region = random.below(LENS.len());
        let bytes = vec![random.below(256) as u8; PAGE + random.below(PAGE)];
        writes.push(((region, random.below(LENS[region] - 2 * PAGE)), bytes));
    }
    writes
}

/// The copies that hold the title's bytes when `lists` were submitted,
/// whatever the way: those whose last refresh of all of them comes behind
/// every step that writes a page of theirs (a copy into one, through either
/// view of a section shown twice; work of ours, which may write anywhere).
/// At least one such step: the others the refreshes in front settle alone.
fn current(lists: &[Vec<Op>], spec: &[(usize, usize, usize)]) -> Vec<usize> {
    // (The two views of one section are the same pages.)
    let pages = |region: usize, off: usize, len: usize| (if region == 3 { 2 } else { region }, off / PAGE, (off + len).div_ceil(PAGE));
    let mut refreshed: Vec<Option<usize>> = vec![None; spec.len()];
    let mut writes: Vec<(usize, Option<(usize, usize, usize)>)> = Vec::new();
    for (at, op) in lists.iter().flatten().enumerate() {
        match *op {
            Op::Refresh(i, false) => refreshed[i] = Some(at),
            Op::Refresh(_, true) => {}
            Op::Copy(to, _, len) => writes.push((at, Some(pages(to.0, to.1, len)))),
            Op::Run(..) => writes.push((at, None)),
        }
    }
    (0..spec.len())
        .filter(|&i| {
            let mine = pages(spec[i].0, spec[i].1, spec[i].2);
            let last = writes
                .iter()
                .filter(|(_, written)| written.is_none_or(|w| w.0 == mine.0 && w.1 < mine.2 && mine.1 < w.2))
                .map(|w| w.0)
                .next_back();
            matches!((refreshed[i], last), (Some(refresh), Some(write)) if refresh > write)
        })
        .collect()
}

/// The copies of every world: many small ones and a few long ones over each
/// kind of title memory.
fn spec(random: &mut Random) -> Vec<(usize, usize, usize)> {
    let mut spec = Vec::new();
    for (region, &len) in LENS.iter().enumerate().take(UPLOAD) {
        for _ in 0..36 {
            spec.push((region, random.below(len - 4096), 16 + random.below(4000)));
        }
        for _ in 0..3 {
            spec.push((region, random.below(len / 2), PAGE + random.below(len / 2 - PAGE)));
        }
    }
    spec
}

/// `VICTORY_WRITES_APART` and `VICTORY_REFRESHED_APART`, each alone and both,
/// against the way before, byte for byte. Every way has title memory of its
/// own (write-watched, a guarded view, a section shown at two addresses) with
/// the same bytes, and the same copies of it. Round by round the title writes
/// here and there (the same in every way's), and a submission of one to
/// three lists refreshes a pick of the copies again and again, with the
/// title's buffer copies between the refreshes: into a ring's two pages or
/// anywhere, onto pages a copy was refreshed from a step before, through one
/// view of a page onto what a copy of the other view holds, going on where
/// the last copy ended; and now and then work of ours that writes anywhere.
/// After every submission each copy holds the same bytes in every way.
///
/// In one round in eight the title also writes while the submission is
/// prepared (after its refreshes in front): the way before takes some of
/// that in its later flushes, the new ones leave it to the next submission
/// (as both do with everything refreshed ahead of a submission's first
/// write), so that round is not compared; the next submission refreshes all
/// copies, and all hold the title's bytes then, in every way.
#[test]
fn writes_apart_hold_the_same_bytes() {
    // (The guards, the views and the askings are the process's.)
    let _one = crate::watch::one_view_test();
    let mut random = Random(0xA9A2_7B17_E5_0001);
    let spec = spec(&mut random);
    let mut worlds: Vec<World> =
        [(false, false), (true, true), (false, true), (true, false)].into_iter().map(|on| World::new(on, &spec)).collect();
    // A page the title shows twice is told apart from one it shows once.
    for world in &worlds {
        for (n, &(at, len)) in world.regions.iter().enumerate() {
            let mut others = Vec::new();
            assert!(crate::inplace::shown_elsewhere_all(at + PAGE, at + 3 * PAGE, 8, &mut others));
            let other = world.regions[5 - n.clamp(2, 3)].0;
            assert_eq!(others, if n == 2 || n == 3 { vec![other + PAGE, other + 2 * PAGE] } else { Vec::new() }, "region {n}");
            // (More of them than asked for: not told.)
            assert_eq!(crate::inplace::shown_elsewhere_all(at, at + len, 2, &mut others), n != 2 && n != 3, "region {n}");
            // What is noted for a write: its page, and the page's other address.
            let mut apart = Apart::default();
            assert!(apart.note(at + PAGE + 5, 1));
            assert!(apart.touches(at + PAGE, at + PAGE + 1) && !apart.touches(at, at + PAGE) && !apart.touches(at + 2 * PAGE, at + len));
            if n == 2 || n == 3 {
                assert!(apart.touches(other + 2 * PAGE - 1, other + 2 * PAGE) && !apart.touches(other + 2 * PAGE, other + len));
            }
        }
    }
    let all: Vec<Vec<Op>> = vec![(0..spec.len()).map(|i| Op::Refresh(i, false)).collect()];
    for world in &mut worlds {
        submit(world, &all, &[]);
    }
    let (mut compared, mut current_seen) = (0, 0);
    for round in 0..160 {
        let writes = title_writes(&mut random, 30);
        let lists = lists(&mut random, spec.len());
        let between = if round % 8 == 7 { title_writes(&mut random, 12) } else { Vec::new() };
        for world in &mut worlds {
            world.write(&writes);
            submit(world, &lists, &between);
        }
        if between.is_empty() {
            compared += 1;
            // Whatever the way: a copy whose last refresh (of all of it)
            // comes behind every write of its pages holds the title's bytes.
            for i in current(&lists, &spec) {
                current_seen += 1;
                for world in &worlds {
                    assert!(
                        world.held(i) == world.title(i),
                        "round {round}: copy {i} ({:?}) with VICTORY_REFRESHED_APART {} and VICTORY_WRITES_APART {} does not hold \
                         the title's bytes, refreshed behind the last write of its pages",
                        spec[i],
                        world.on.0,
                        world.on.1
                    );
                }
            }
            for i in 0..spec.len() {
                for world in &worlds[1..] {
                    assert!(
                        world.held(i) == worlds[0].held(i),
                        "round {round}: copy {i} ({:?}) with VICTORY_REFRESHED_APART {} and VICTORY_WRITES_APART {} holds other \
                         bytes than the way before",
                        spec[i],
                        world.on.0,
                        world.on.1
                    );
                }
            }
        }
        if !between.is_empty() || round % 20 == 0 {
            for world in &mut worlds {
                submit(world, &all, &[]);
                for i in 0..spec.len() {
                    assert!(
                        world.held(i) == world.title(i),
                        "round {round}: copy {i} ({:?}) with VICTORY_REFRESHED_APART {} and VICTORY_WRITES_APART {} does not hold \
                         the title's bytes after a refresh of all copies",
                        spec[i],
                        world.on.0,
                        world.on.1
                    );
                }
            }
        }
    }
    assert!(compared >= 100 && current_seen > 300, "{compared} rounds compared, {current_seen} copies known current");
    // The ways were not the same way: the new ones passed refreshes over.
    let [before, both, at_submission, at_recording] = &worlds[..] else { unreachable!() };
    assert_eq!(before.asked[2], 0);
    assert_eq!(at_recording.asked[2], 0);
    assert!(at_submission.asked[2] > 1000, "{:?}", at_submission.asked);
    assert_eq!(at_submission.steps, before.steps);
    assert!(at_recording.steps + 200 < before.steps, "{} steps against {}", at_recording.steps, before.steps);
    assert_eq!(both.steps, at_recording.steps);
    assert!(both.asked[0] < before.asked[0]);
    // What was still queued behind the title's writes: far less.
    let queued = |w: &World| w.asked[0] - w.asked[1];
    assert!(queued(at_submission) * 4 < queued(before) * 3, "{} queued against {}", queued(at_submission), queued(before));
    assert!(queued(both) * 4 < queued(before) * 3, "{} queued against {}", queued(both), queued(before));
}

/// What a list records with `VICTORY_REFRESHED_APART` against the way
/// before, over any order of refreshes and copies (by numbers alone, no
/// memory behind them): it records a refresh only where the way before does;
/// and where it leaves one out, it recorded the same range earlier and no
/// copy since wrote a page of that range.
#[test]
fn a_refresh_left_out_was_recorded_before_every_copy_near_it() {
    const BASE: usize = 0x7A00_0000_0000;
    let mut random = Random(0xA9A2_7B17_E5_0002);
    let mut left_out = 0;
    for _ in 0..200 {
        let (mut old, mut new) = (Deferred::default(), Deferred::default());
        // Per range: the step that last recorded it the new way.
        let mut recorded: std::collections::HashMap<(usize, usize, usize), usize> = Default::default();
        // The copies: the step, the pages (from, to).
        let mut copies: Vec<(usize, usize, usize)> = Vec::new();
        let ranges: Vec<(usize, usize, usize)> = (0..40)
            .map(|i| (i / 2 + 1, BASE + random.below(64 * PAGE), 16 + random.below(if i % 8 == 0 { 3 * PAGE } else { 4000 })))
            .collect();
        for step in 0..600 {
            if random.below(12) == 0 {
                let most = if random.below(8) == 0 { 2 * PAGE } else { 3000 };
                let (at, len) = (BASE + random.below(64 * PAGE), random.below(most));
                REFRESHED_APART_TEST.set(Some(false));
                old.title_written_at(at, len);
                REFRESHED_APART_TEST.set(Some(true));
                new.title_written_at(at, len);
                if len != 0 {
                    copies.push((step, at / PAGE, (at + len).div_ceil(PAGE)));
                }
                // Work of ours that may write anywhere.
                if random.below(40) == 0 {
                    old.title_written();
                    new.title_written();
                    copies.push((step, 0, usize::MAX));
                }
                continue;
            }
            let key = ranges[random.below(ranges.len())];
            let (was, now) = (old.refresh_due(key.0, key.1, key.2), new.refresh_due(key.0, key.1, key.2));
            assert!(was || !now, "a refresh recorded only the new way");
            if now {
                recorded.insert(key, step);
            } else if was {
                left_out += 1;
                let since = *recorded.get(&key).expect("a refresh left out that was never recorded");
                let (first, last) = (key.1 / PAGE, (key.1 + key.2).div_ceil(PAGE));
                assert!(
                    copies.iter().all(|&(at, from, to)| at < since || to <= first || last <= from),
                    "a refresh left out behind a copy that wrote a page of it"
                );
            }
        }
    }
    REFRESHED_APART_TEST.set(None);
    assert!(left_out > 10_000, "{left_out}");
}

/// What [`Apart`] says is written is never less than what was: with few
/// ranges the pages themselves, with many those and what lies between the nearest.
#[test]
fn ranges_kept_apart_never_miss_a_written_page() {
    let mut random = Random(0xA9A2_7B17_E5_0003);
    for round in 0..400 {
        let mut apart = Apart::default();
        assert!(apart.is_empty() && !apart.touches(0, usize::MAX));
        let mut pages = std::collections::BTreeSet::new();
        let writes = 1 + random.below(if round % 2 == 0 { 8 } else { 200 });
        for _ in 0..writes {
            let (at, len) = (random.below(4096 * PAGE), random.below(3 * PAGE));
            if len != 0 {
                apart.add(at / PAGE * PAGE, (at + len).div_ceil(PAGE) * PAGE);
                pages.extend(at / PAGE..(at + len).div_ceil(PAGE));
                assert!(apart.ranges.windows(2).all(|w| w[0].1 < w[1].0) && apart.ranges.iter().all(|r| r.0 < r.1));
            }
        }
        let mut exact = 0;
        for _ in 0..300 {
            let (from, len) = (random.below(4096 * PAGE), 1 + random.below(2 * PAGE));
            let written = pages.range(from / PAGE..(from + len).div_ceil(PAGE)).next().is_some();
            let said = apart.touches(from, from + len);
            assert!(said || !written, "round {round}: a written page not told");
            exact += usize::from(said == written);
        }
        // (Few writes are kept apart exactly.)
        if writes <= Apart::MOST {
            assert_eq!(exact, 300, "round {round}");
        }
        apart.clear();
        assert!(apart.is_empty() && !apart.touches(0, usize::MAX));
    }
}

/// A frame outdoors, by the counts of 2026-11-30's log (49 flushes of 8,680
/// refreshes, 7,383 of them known to copy nothing; some 20,000 refresh steps
/// of 4,500 copies): 10 submissions of 3 lists, each refreshing 450 copies of
/// its own and 150 that all of them refresh, a list's draws asking for each
/// several times, with 5 copies of the title's into a ring between them
/// (`VICTORY_BENCH_COPIES`); one copy in six written by the title each frame,
/// and a few copies lying in the ring's pages. Prints, per frame and for
/// each way, the recording's and the preparing's time and what was recorded,
/// queued and flushed. Run with
/// `cargo test --release -p victory-gpu writes_apart_bench -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark"]
fn writes_apart_bench() {
    let _one = crate::watch::one_view_test();
    const LEN: usize = 1024 * PAGE;
    const RING: usize = 16 * PAGE;
    const SUBMISSIONS: usize = 10;
    const OWN: usize = 450;
    const SHARED: usize = 150;
    const FRAMES: usize = 40;
    let writes: usize = std::env::var("VICTORY_BENCH_COPIES").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    for on in [(false, false), (false, true), (true, false), (true, true), (false, false), (true, true)] {
        let mut random = Random(0xBE5_A9A2_0000_0001);
        // Write-watched memory, a view, the ring (in the view), upload memory.
        let lens = [LEN, LEN, RING, 64 * PAGE];
        let view_at = view(section(LEN + RING), LEN + RING);
        let regions = vec![(watched(LEN), LEN), (view_at, LEN), (view_at + LEN, RING), (memory(lens[3]), lens[3])];
        for &(at, len) in &regions {
            // SAFETY: memory of the test's own.
            unsafe { std::ptr::write_bytes(at as *mut u8, 7, len) };
        }
        let mut world = World { on, regions, copies: Vec::new(), steps: 0, asked: [0; 5] };
        for i in 0..SUBMISSIONS * OWN + SHARED {
            // (Eight of those every submission refreshes lie in the ring.)
            let (region, off, len) = if i >= SUBMISSIONS * OWN + SHARED - 8 {
                (2, random.below(RING - 4096), 64 + random.below(4000))
            } else if random.below(40) == 0 {
                (random.below(2), random.below(LEN / 2), PAGE + random.below(4 * PAGE))
            } else {
                (random.below(2), random.below(LEN - 8192), 64 + random.below(4000))
            };
            let (at, data) = (world.regions[region].0 + off, memory(len));
            world.copies.push((Shadow::unbacked(at as u64, data as *mut u8, len as u64, false), data, at, len));
        }
        // Taken once, whole.
        let all: Vec<Vec<Op>> = vec![(0..world.copies.len()).map(|i| Op::Refresh(i, false)).collect()];
        submit(&mut world, &all, &[]);
        (world.steps, world.asked) = (0, [0; 5]);
        let flushed = || [0, 1, 2].map(|i| super::FLUSHES[i].load(Ordering::Relaxed));
        let before = flushed();
        let mut took = [std::time::Duration::ZERO; 2];
        let mut ring = 0;
        for frame in 0..FRAMES {
            for s in 0..SUBMISSIONS {
                let mine: Vec<usize> = (s * OWN..(s + 1) * OWN).chain(SUBMISSIONS * OWN..SUBMISSIONS * OWN + SHARED).collect();
                // One copy in six of this submission's written by the title.
                for &i in &mine {
                    if random.below(6) == 0 {
                        let (_, _, at, len) = world.copies[i];
                        // SAFETY: title memory of the test's own.
                        unsafe { ((at + random.below(len.min(4096))) as *mut u8).write_volatile(frame as u8) };
                    }
                }
                // Three lists; in each, runs of draws that ask for some of
                // the copies, and the title's copies into the ring between.
                let lists: Vec<Vec<Op>> = (0..3)
                    .map(|_| {
                        let mut list = Vec::new();
                        for part in 0..=writes {
                            for &i in &mine {
                                if random.below(4) == 0 {
                                    list.push(Op::Refresh(i, false));
                                }
                            }
                            // (A third of the lists' parts end with a copy: 5 a submission.)
                            if part < writes && random.below(3) == 0 {
                                let len = 256 + random.below(3840);
                                ring = (ring + len) % (RING - 8192);
                                list.push(Op::Copy((2, ring), (3, random.below(lens[3] - len)), len));
                            }
                        }
                        list
                    })
                    .collect();
                let [recording, preparing] = submit(&mut world, &lists, &[]);
                took[0] += recording;
                took[1] += preparing;
            }
        }
        let after = flushed();
        let per = |n: u64| n as f64 / FRAMES as f64;
        println!(
            "VICTORY_REFRESHED_APART {} VICTORY_WRITES_APART {}: recording {:.2} ms a frame, preparing {:.2} ms; {:.0} refresh steps \
             recorded, {:.0} asked for, {:.0} dismissed as done ahead ({:.0} across title writes), {:.0} flushed in {:.0} flushes, \
             {:.0} of them known to copy nothing",
            if on.0 { "on " } else { "off" },
            if on.1 { "on " } else { "off" },
            took[0].as_secs_f64() * 1e3 / FRAMES as f64,
            took[1].as_secs_f64() * 1e3 / FRAMES as f64,
            per(world.steps),
            per(world.asked[0]),
            per(world.asked[1]),
            per(world.asked[2]),
            per(after[1] - before[1]),
            per(after[0] - before[0]),
            per(after[2] - before[2]),
        );
    }
}
