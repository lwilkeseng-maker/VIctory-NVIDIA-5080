//! Phase 0 of `docs/cpu-gpu-memory-design.md` (diagnostics builds): how much
//! of the submitting thread's per-frame memory work falls on each class of
//! title memory, by the attributes the title gave the memory when it asked
//! for it.
//!
//! The title's `XMemVirtualAlloc` calls name each range: write-combined
//! (protection bit `0x400`, memory the title's CPU writes and does not read),
//! uncached (`0x200`), or cached; at an address of the title's own or of ours;
//! a reservation that physical pages are mapped into later, or committed
//! memory. Every 5 s a line says, per class, what was allocated, and per
//! frame: the refreshes' checks (`Shadow::nothing_new`) and how many found
//! nothing new, the refreshes that copied (`Shadow::update`), their bytes and
//! time, the write watch's pages walked (`watch::kernel_written`), and what
//! went up to copies in the card's memory (`shadow::card_dirty`).
//!
//! Release builds keep the entry point ([`region`]) and do nothing.

/// A range of title memory the title asked for: how its CPU reaches it, and
/// whether the address was its own.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Range {
    start: usize,
    end: usize,
    class: usize,
}

/// The classes: by how the CPU reaches the memory (write-combined, uncached,
/// cached) and by whose address it is (ours, the title's); and memory of no
/// range the title asked for.
#[cfg(feature = "diagnostics")]
pub(crate) const CLASSES: [&str; 8] = ["wc/ours", "wc/fixed", "uncached/ours", "uncached/fixed", "cached/ours", "cached/fixed", "other", "cpu-only"];
#[cfg(feature = "diagnostics")]
const OTHER: usize = 6;
/// Memory the title asked for with the CPU flag alone (the console's `XMEM_CPU`, bit 0 without bit 1):
/// the GPU cannot reach it there. [GDK-informed]
#[cfg(feature = "diagnostics")]
const CPU_ONLY: usize = 7;

#[cfg(feature = "diagnostics")]
static RANGES: std::sync::RwLock<Vec<Range>> = std::sync::RwLock::new(Vec::new());

/// Per class, since the start: ranges asked for, their bytes, of those the
/// bytes of reservations for physical pages, and of ranges with an address
/// limit (32-bit and the like).
#[cfg(feature = "diagnostics")]
static ASKED: [[std::sync::atomic::AtomicU64; 4]; 8] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 8];

/// Per class, since the last line: refresh checks, of them nothing new;
/// refreshes that copied, their bytes, their nanoseconds; write-watch pages
/// (4 KiB) walked; bytes taken for copies in the card's memory; write-watch
/// askings the kernel refused (memory not write-watched); guard blocks made
/// read-only; write faults on guarded blocks.
#[cfg(feature = "diagnostics")]
static WORK: [[std::sync::atomic::AtomicU64; 10]; 8] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 10] }; 8];

/// A range of title memory the title asked for (`xmem`'s `XMemVirtualAlloc`):
/// `protect` the console's protection, `fixed` whether the title named the
/// address, `reservation` whether physical pages are mapped into it later,
/// `limited` whether its address had to lie under a limit.
pub fn region(at: usize, len: usize, protect: u32, flags: u64, fixed: bool, reservation: bool, limited: bool) {
    // Memory the title must write back from its caches (all builds: `VICTORY_CLWB_DIRTY`).
    crate::write_back::region(at, len, protect, flags);
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        if at == 0 || len == 0 {
            return;
        }
        let how = if protect & 0x400 != 0 {
            0
        } else if protect & 0x200 != 0 {
            2
        } else {
            4
        };
        let class = if flags & 3 == 1 { CPU_ONLY } else { how + usize::from(fixed) };
        let asked = &ASKED[class];
        asked[0].fetch_add(1, Relaxed);
        asked[1].fetch_add(len as u64, Relaxed);
        if reservation {
            asked[2].fetch_add(len as u64, Relaxed);
        }
        if limited {
            asked[3].fetch_add(len as u64, Relaxed);
        }
        let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
        let at_place = ranges.partition_point(|r| r.start < at);
        ranges.insert(at_place, Range { start: at, end: at + len, class });
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, len, protect, flags, fixed, reservation, limited);
}

/// The class of title address `at`: the newest range that holds it.
#[cfg(feature = "diagnostics")]
pub(crate) fn class_of(at: usize) -> usize {
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let after = ranges.partition_point(|r| r.start <= at);
    // A few overlap (a reservation and a commit in it): the nearest start
    // below that still holds the address.
    ranges[..after].iter().rev().take(8).find(|r| at < r.end).map_or(OTHER, |r| r.class)
}

#[cfg(feature = "diagnostics")]
fn add(at: usize, what: usize, n: u64) {
    WORK[class_of(at)][what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// A refresh check of `[at, ..)`, and whether it found nothing new.
#[cfg(feature = "diagnostics")]
pub(crate) fn checked(at: usize, nothing: bool) {
    let class = class_of(at);
    WORK[class][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if nothing {
        WORK[class][1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A refresh of `[at, ..)` that copied `bytes` in `ns`.
#[cfg(feature = "diagnostics")]
pub(crate) fn refreshed(at: usize, bytes: usize, ns: u64) {
    let class = class_of(at);
    use std::sync::atomic::Ordering::Relaxed;
    WORK[class][2].fetch_add(1, Relaxed);
    WORK[class][3].fetch_add(bytes as u64, Relaxed);
    WORK[class][4].fetch_add(ns, Relaxed);
    tick();
}

/// The write watch was asked about `pages` pages of `page_bytes` from
/// `first_page`: walked, or refused by the kernel.
#[cfg(feature = "diagnostics")]
pub(crate) fn walked(first_page: usize, pages: usize, page_bytes: usize, done: bool) {
    if done {
        add(first_page * page_bytes, 5, pages as u64 * page_bytes as u64 / 4096);
    } else {
        add(first_page * page_bytes, 7, 1);
    }
}

/// `bytes` of the copy at title address `at` went up to its card side.
#[cfg(feature = "diagnostics")]
pub(crate) fn carded(at: usize, bytes: usize) {
    add(at, 6, bytes as u64);
}

/// A guard block at title address `at` was made read-only.
#[cfg(feature = "diagnostics")]
pub(crate) fn guarded(at: usize) {
    add(at, 8, 1);
}

/// A write fault at title address `at` on a guarded block, by the instruction at `rip`.
#[cfg(feature = "diagnostics")]
pub(crate) fn faulted(at: usize, rip: usize) {
    let class = class_of(at);
    WORK[class][9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if class == CPU_ONLY {
        writer(rip);
    }
}

/// The instructions whose writes fault on the CPU-only view, by a hash of their address: the
/// address and the count since the last line. A slot taken by another address stays its own.
#[cfg(feature = "diagnostics")]
static WRITERS: [(std::sync::atomic::AtomicUsize, std::sync::atomic::AtomicU64); 256] =
    [const { (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicU64::new(0)) }; 256];
/// Faults on the CPU-only view whose instruction found no slot.
#[cfg(feature = "diagnostics")]
static WRITERS_LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
fn writer(rip: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let first = (rip as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> 56;
    for probe in 0..8 {
        let (there, n) = &WRITERS[(first + probe) & 255];
        let had = there.compare_exchange(0, rip, Relaxed, Relaxed).unwrap_or_else(|had| had);
        if had == 0 || had == rip {
            n.fetch_add(1, Relaxed);
            return;
        }
    }
    WRITERS_LOST.fetch_add(1, Relaxed);
}

/// The busiest writers to the CPU-only view since the last line, per frame: image+offset count.
#[cfg(feature = "diagnostics")]
fn writers(frames: f64) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let mut all: Vec<(u64, usize)> = WRITERS.iter().map(|(rip, n)| (n.swap(0, Relaxed), rip.load(Relaxed))).filter(|w| w.0 > 0).collect();
    all.sort_unstable_by_key(|w| std::cmp::Reverse(w.0));
    let lost = WRITERS_LOST.swap(0, Relaxed);
    let mut line: Vec<String> = all
        .iter()
        .take(16)
        .map(|&(n, rip)| {
            let (image, offset) = crate::titlewrite::place(rip).unwrap_or_default();
            format!("{image}+{offset:#x} {:.1}", n as f64 / frames)
        })
        .collect();
    if lost > 0 {
        line.push(format!("(no slot {:.1})", lost as f64 / frames));
    }
    line.join(", ")
}

/// A line every 5 s.
#[cfg(feature = "diagnostics")]
fn tick() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last == 0 {
        let _ = LAST.compare_exchange(0, now, Relaxed, Relaxed);
        FRAME.store(crate::frame::current(), Relaxed);
        return;
    }
    if now < last + 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let frame = crate::frame::current();
    let frames = frame.saturating_sub(FRAME.swap(frame, Relaxed)).max(1) as f64;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let mut asked = String::new();
    let mut work = String::new();
    for (class, name) in CLASSES.iter().enumerate() {
        let [n, bytes, reserved, limited] = [0, 1, 2, 3].map(|i| ASKED[class][i].load(Relaxed));
        if n > 0 {
            asked.push_str(&format!(
                " {name}: {n} ranges {:.0} MB ({:.0} MB reservations for physical pages, {:.0} MB under an address limit);",
                mb(bytes),
                mb(reserved),
                mb(limited)
            ));
        }
        let w = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| WORK[class][i].swap(0, Relaxed));
        if w.iter().any(|&v| v > 0) {
            work.push_str(&format!(
                " {name}: {:.0} checks ({:.0} nothing new), {:.0} refreshes copying {:.2} MB in {:.2} ms, write watch {:.0} MB walked ({:.0} askings refused), {:.2} MB to card copies, {:.0} blocks guarded, {:.0} write faults;",
                w[0] as f64 / frames,
                w[1] as f64 / frames,
                w[2] as f64 / frames,
                mb(w[3]) / frames,
                w[4] as f64 / 1e6 / frames,
                mb(w[5] * 4096) / frames,
                w[7] as f64 / frames,
                mb(w[6]) / frames,
                w[8] as f64 / frames,
                w[9] as f64 / frames
            ));
        }
    }
    tracing::info!("memory census, asked for since the start:{asked}");
    tracing::info!("memory census, per frame over {frames:.0} frames:{work}");
    let [declared, left] = [0, 1].map(|i| crate::shadow::GPU_RO_DECLARED[i].load(Relaxed));
    tracing::info!(
        "memory census: shader writes declared over memory the console has the GPU read only, since the start: {:.0} MB, {:.0} MB of them left out (VICTORY_GPU_READ_ONLY_NO_BACK)",
        mb(declared),
        mb(left)
    );
    let writers = writers(frames);
    if !writers.is_empty() {
        tracing::info!("memory census: write faults on the CPU-only view by instruction, per frame: {writers}");
    }
    crate::write_back::line(frames);
    crate::fence::latency::line(frames);
    crate::indirect::cost_line(frames);
    crate::draw::overhead::line(frames);
    crate::host::flight_stamps::line(frames);
}
