//! The card's time in our native DXR work, by part (`VICTORY_DXR_CARD_TIME=1`;
//! off by default, in every build).
//!
//! The flight stamps (diagnostics builds, run 95) put native DXR builds and
//! copies at ~2.3 ms of card time a frame as one sum. To know which part of it
//! is worth cutting, each list of ours in `crate::dxr` gets a timestamp where
//! the kind of work it records changes (and one where it begins and ends):
//! full builds of bottom levels, their updates, the static extractions (the
//! decode pass and the build), top levels (the instance patch pass and the
//! build), copies, and the lists of their own (static upgrades, compactions,
//! empty top levels, deferred extractions); what the list does before and
//! after its operations (the barriers, the copy of the compacted sizes)
//! goes to "edges". Our hit-data gather pass is recorded inside a bottom
//! level's build and counted with it.
//!
//! A run of the same kind is not cut: there is no stamp between two builds,
//! and each operation already ends at a wait for every earlier write, so the
//! stamps add no wait of their own. Each list takes a block of the
//! timestamp ring and resolves its stamps into the read-back buffer itself;
//! they are read when the submission they went with has finished on the card
//! (`crate::dxr::finish_submission`, behind the host fence), and the block is
//! zeroed after. Every 5 s a line gives the per-frame averages ([`line`]).

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::host::Host;

/// What ran between two stamps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Part {
    /// Bottom levels built in full (with our hit-data gather).
    Builds = 0,
    /// Bottom levels the title asked to update (`PERFORM_UPDATE`).
    Updates = 1,
    /// Static bottom levels: the decode of the console's structure and the build.
    Static = 2,
    /// Top levels: the instance patch pass and the build.
    Tlas = 3,
    /// Copies the title asked for.
    Copies = 4,
    /// The list of static upgrades (several geometries a bottom level).
    Upgrades = 5,
    /// The list of compaction copies.
    Compactions = 6,
    /// The list that makes newly placed top levels valid and empty.
    EmptyTlas = 7,
    /// The list of extractions put off for room in the read-back buffer.
    Readbacks = 8,
    /// Barriers and copies before and after a list's operations.
    Edges = 9,
    /// Kinds together past the last stamp a list has room for.
    Mixed = 10,
}

const PARTS: usize = 11;
const NAMES: [&str; PARTS] = [
    "builds", "updates", "static", "tlas", "copies", "upgrades", "compactions", "empty_tlas", "readbacks", "edges", "mixed",
];

/// Stamps a list at most.
const PER_LIST: usize = 64;
/// Blocks of [`PER_LIST`] in the ring: a list's block comes round again
/// after this many lists (some 5-20 a frame).
const BLOCKS: u32 = 1024;
/// A span longer than this is not a span (a stamp the card never wrote over
/// an old one): not counted.
const LONGEST_NS: u64 = 1_000_000_000;

/// Whether the card's time in our DXR lists is measured.
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_DXR_CARD_TIME")
}

struct Made {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The read-back buffer's ticks, mapped for good.
    mapped: usize,
    /// Ticks a second of the queue's clock.
    frequency: u64,
}

// SAFETY: free-threaded host objects and a mapping read behind the fence.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

static MADE: OnceLock<Option<Made>> = OnceLock::new();
/// The next block of the ring.
static NEXT: AtomicU32 = AtomicU32::new(0);

fn made(host: &Host) -> Option<&'static Made> {
    MADE.get_or_init(|| make(host)).as_ref()
}

fn make(host: &Host) -> Option<Made> {
    let stamps = BLOCKS * PER_LIST as u32;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(stamps) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation; the buffer is mapped once and stays so.
    unsafe {
        host.device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: stamps, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        host.device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        let (heap, back) = (heap?, back?);
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        let frequency = host.timestamp_frequency();
        if mapped.is_null() || frequency == 0 {
            return None;
        }
        // (Zero: a stamp not written yet reads as none.)
        std::ptr::write_bytes(mapped.cast::<u8>(), 0, stamps as usize * 8);
        tracing::info!(
            "the card's time in native DXR work is measured by part (VICTORY_DXR_CARD_TIME=1), a line every 5 s"
        );
        Some(Made { heap, back, mapped: mapped as usize, frequency })
    }
}

/// One list's stamps while it is recorded.
pub(super) struct Timer {
    made: Option<&'static Made>,
    first: u32,
    /// Stamps written.
    used: usize,
    /// What ran from stamp `i` to stamp `i + 1`.
    parts: [Part; PER_LIST],
    current: Part,
}

/// One list's stamps, recorded: read when its submission has finished.
pub(super) struct Stamped {
    first: u32,
    used: usize,
    parts: [Part; PER_LIST],
}

impl Timer {
    /// A timer for a list about to be recorded; it stamps nothing until the
    /// first [`Timer::part`].
    pub(super) fn new(host: &Host) -> Timer {
        let made = if on() { made(host) } else { None };
        let first = if made.is_some() { (NEXT.fetch_add(1, Relaxed) % BLOCKS) * PER_LIST as u32 } else { 0 };
        Timer { made, first, used: 0, parts: [Part::Mixed; PER_LIST], current: Part::Edges }
    }

    /// The last stamp counted in `used` goes onto `list`.
    fn stamp(&self, list: &ID3D12GraphicsCommandList) {
        let Some(m) = self.made else { return };
        // SAFETY: an open list and a stamp of this list's own block.
        unsafe { list.EndQuery(&m.heap, D3D12_QUERY_TYPE_TIMESTAMP, self.first + self.used as u32 - 1) };
    }

    /// The bookkeeping of [`Timer::part`]: whether a stamp goes here (it is
    /// then counted in `used`).
    fn change(&mut self, part: Part) -> bool {
        if self.used > 0 && part == self.current {
            return false;
        }
        if self.used >= PER_LIST - 1 {
            // Room for the last stamp only: what follows is mixed.
            self.current = Part::Mixed;
            return false;
        }
        if self.used > 0 {
            self.parts[self.used - 1] = self.current;
        }
        self.used += 1;
        self.current = part;
        true
    }

    /// What `list` records from here is `part`: a stamp if that is a change
    /// (or the first), and while the block has room for the last one.
    pub(super) fn part(&mut self, list: &ID3D12GraphicsCommandList, part: Part) {
        if self.made.is_some() && self.change(part) {
            self.stamp(list);
        }
    }

    /// The list ends here: its last stamp, and the resolve of its block.
    pub(super) fn end(mut self, list: &ID3D12GraphicsCommandList) -> Option<Stamped> {
        let m = self.made?;
        if self.used == 0 {
            return None;
        }
        self.parts[self.used - 1] = self.current;
        self.used += 1;
        self.stamp(list);
        // SAFETY: an open list, our heap and the block's own bytes of our
        // read-back buffer.
        unsafe {
            list.ResolveQueryData(
                &m.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                self.first,
                self.used as u32,
                &m.back,
                u64::from(self.first) * 8,
            )
        };
        Some(Stamped { first: self.first, used: self.used, parts: self.parts })
    }
}

/// Since the last line: nanoseconds by part, then the lists read.
static TOTALS: [AtomicU64; PARTS + 1] = [const { AtomicU64::new(0) }; PARTS + 1];

/// The lists of a submission the card has finished: their stamps are read,
/// added up by part, and zeroed.
pub(super) fn read(stamped: &[Stamped]) {
    let Some(m) = MADE.get().and_then(Option::as_ref) else {
        return;
    };
    for s in stamped {
        // SAFETY: the block's ticks in the mapped read-back buffer; the card
        // resolved them before the submission's fence value was reached.
        let ticks: Vec<u64> = unsafe {
            let p = (m.mapped as *mut u64).add(s.first as usize);
            let ticks = (0..s.used).map(|i| p.add(i).read_volatile()).collect();
            std::ptr::write_bytes(p, 0, s.used);
            ticks
        };
        for (i, ns) in spans(&ticks, m.frequency).into_iter().enumerate() {
            if let Some(ns) = ns {
                TOTALS[s.parts[i] as usize].fetch_add(ns, Relaxed);
            }
        }
        TOTALS[PARTS].fetch_add(1, Relaxed);
    }
}

/// Nanoseconds between each stamp and the next, of a clock of `frequency`
/// ticks a second; none where a stamp was not written (0), the clock went
/// back, or the span is too long to be one.
fn spans(ticks: &[u64], frequency: u64) -> Vec<Option<u64>> {
    ticks
        .windows(2)
        .map(|w| {
            if w[0] == 0 || w[1] < w[0] || frequency == 0 {
                return None;
            }
            let ns = ((w[1] - w[0]) as u128 * 1_000_000_000 / u128::from(frequency)) as u64;
            (ns <= LONGEST_NS).then_some(ns)
        })
        .collect()
}

/// Frames and when the 5 s began.
static WINDOW: Mutex<Option<(std::time::Instant, f64)>> = Mutex::new(None);

/// From the frame-rate line, with the frames since its last: every 5 s a
/// line of the per-frame averages.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(frames) = crate::host::pipestats::five_seconds(&WINDOW, frames) else {
        return;
    };
    let totals: [u64; PARTS + 1] = std::array::from_fn(|i| TOTALS[i].swap(0, Relaxed));
    tracing::info!("{}", format_line(&totals, frames));
}

fn format_line(totals: &[u64; PARTS + 1], frames: f64) -> String {
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let all: u64 = totals[..PARTS].iter().sum();
    let parts: Vec<String> = NAMES.iter().zip(totals).map(|(name, &ns)| format!("{name} {:.3}", ms(ns))).collect();
    format!(
        "native DXR card time per frame over {frames:.0} frames: {:.3} ms in {:.1} lists ({} ms)",
        ms(all),
        totals[PARTS] as f64 / frames,
        parts.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_are_nanoseconds_and_skip_what_was_not_written() {
        // 10 MHz: a tick is 100 ns.
        assert_eq!(spans(&[1_000, 1_010, 1_030], 10_000_000), vec![Some(1_000), Some(2_000)]);
        // A stamp not written, and one before the last.
        assert_eq!(spans(&[0, 5, 4, 9], 1_000_000_000), vec![None, None, Some(5)]);
        // A stale stamp seconds away.
        assert_eq!(spans(&[1, 5_000_000_000], 1_000_000_000), vec![None]);
        assert_eq!(spans(&[7], 1), Vec::<Option<u64>>::new());
    }

    #[test]
    fn the_line_names_every_part_per_frame() {
        let mut totals = [0u64; PARTS + 1];
        totals[Part::Builds as usize] = 4_000_000;
        totals[Part::Tlas as usize] = 1_000_000;
        totals[PARTS] = 20;
        let text = format_line(&totals, 2.0);
        assert!(text.starts_with("native DXR card time per frame over 2 frames: 2.500 ms in 10.0 lists ("), "{text}");
        assert!(text.contains("builds 2.000, updates 0.000, static 0.000, tlas 0.500, copies 0.000"), "{text}");
        assert!(text.ends_with("edges 0.000, mixed 0.000 ms)"), "{text}");
    }

    /// On the card (none: returns): a list's stamps go where its kind of
    /// work changes and at its end, resolve into its block, and are read
    /// and zeroed once it has run.
    #[test]
    fn a_lists_stamps_are_read_once_it_has_run() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(m) = made(host) else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        // The ring's last block: not one a list of the switch takes first.
        let first = (BLOCKS - 1) * PER_LIST as u32;
        let mut t = Timer { made: Some(m), first, used: 0, parts: [Part::Mixed; PER_LIST], current: Part::Edges };
        t.part(&list.list, Part::Builds);
        t.part(&list.list, Part::Builds);
        t.part(&list.list, Part::Tlas);
        let stamped = t.end(&list.list).expect("stamps");
        assert_eq!(stamped.used, 3);
        list.close();
        host.execute(&[&list]);
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        // SAFETY: the block's ticks, resolved by a list that has run.
        let ticks: Vec<u64> = (0..3).map(|i| unsafe { (m.mapped as *const u64).add(first as usize + i).read_volatile() }).collect();
        assert!(ticks.iter().all(|&t| t != 0), "{ticks:?}");
        assert!(spans(&ticks, m.frequency).iter().all(Option::is_some), "{ticks:?}");
        let lists = TOTALS[PARTS].load(Relaxed);
        read(std::slice::from_ref(&stamped));
        assert!(TOTALS[PARTS].load(Relaxed) > lists);
        // SAFETY: as above.
        assert_eq!(unsafe { (m.mapped as *const u64).add(first as usize).read_volatile() }, 0);
    }

    fn timer() -> Timer {
        Timer { made: None, first: 0, used: 0, parts: [Part::Mixed; PER_LIST], current: Part::Edges }
    }

    #[test]
    fn a_stamp_goes_where_the_kind_of_work_changes() {
        let mut t = timer();
        assert!(t.change(Part::Builds));
        assert!(!t.change(Part::Builds));
        assert!(!t.change(Part::Builds));
        assert!(t.change(Part::Tlas));
        assert!(t.change(Part::Edges));
        assert_eq!(t.used, 3);
        assert_eq!(&t.parts[..2], &[Part::Builds, Part::Tlas]);
        assert_eq!(t.current, Part::Edges);
    }

    #[test]
    fn past_the_blocks_room_the_rest_is_mixed() {
        let mut t = timer();
        let kinds = [Part::Builds, Part::Updates];
        for i in 0..PER_LIST * 2 {
            t.change(kinds[i % 2]);
        }
        // Room is kept for the last stamp.
        assert_eq!(t.used, PER_LIST - 1);
        assert_eq!(t.current, Part::Mixed);
        assert!(!t.change(Part::Copies));
        assert_eq!(t.current, Part::Mixed);
        // Stamp i + 1 went where kind i + 1 began: kind i ran up to it.
        assert_eq!(&t.parts[..2], &[Part::Builds, Part::Updates]);
        assert_eq!(t.parts[PER_LIST - 3], Part::Updates);
        assert_eq!(NAMES.len(), PARTS);
        assert_eq!(NAMES[Part::Mixed as usize], "mixed");
        assert_eq!(NAMES[Part::EmptyTlas as usize], "empty_tlas");
    }
}
