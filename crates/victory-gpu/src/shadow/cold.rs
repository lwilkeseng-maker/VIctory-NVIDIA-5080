//! The CPU sides of copies in the card's memory, given back to Windows where
//! they are cold (`VICTORY_COLD_SIDES=<seconds>`; off by default).
//!
//! Why: a title buffer's copy in the card's memory keeps a CPU side of the
//! same size in the PC's memory (`Card::staging`): 1.4 GB in 158 copies of
//! 14.06 MB and 1.6 GB of 64 MB shared blocks in the city (2026-11-30), about
//! an eighth of the process's private working set. With the sends taken into
//! each submission's own memory (`VICTORY_SEND_OWN`, on by default) the card
//! never reads that side; it is only what a refresh compares title memory
//! with (`VICTORY_TAKE_FINE`, `land_echo`, `send_changed`) and where a send's
//! bytes are taken from right after the refresh that put them there. Most of
//! it (geometry, static buffers: class B of `docs/cpu-gpu-memory-design.md`)
//! is written at load and never again, so its bytes sit in memory to be
//! compared with nothing.
//!
//! So, with the switch, the CPU sides of title buffers' copies in the card's
//! memory are pageable memory of the process (`CardCpu::Private`, as with
//! `VICTORY_CARD_CPU_HEAP=1`), and every `<seconds>` a sweep on a thread of
//! its own gives back to Windows (`DiscardVirtualMemory`, then out of the
//! working set) the 64 KiB pages of them that no refresh put bytes into
//! since the sweep before, and marks them dropped. The card's side keeps
//! the bytes. A page dropped is, for the next refresh that finds it written,
//! a page the copy never held: taken whole and sent whole (`copy_stale`),
//! as at the copy's first use, and held again from then on. A page no
//! refresh finds written costs nothing.
//!
//! Left alone (their CPU side is more than a reference): copies shaders were
//! ever declared to write (landings compare the card's bytes with it), with
//! a "before" twin, keeping shaders' stores (`changes_only`: what shaders
//! write by address is only on the card, and the CPU side says which dwords
//! the title changed), windows outside buffers, arenas by address, memory
//! not write-watched (taken whole at every refresh anyway). A copy that
//! shaders come to write after pages were dropped takes them back first
//! ([`Shadow::mark_written`]): title memory's bytes into the CPU side and
//! sent, so that the card, the CPU side and title memory agree before any
//! landing compares them.
//!
//! What it costs: on the refresh path a bit looked at per page taken and a
//! bit set per page touched (atomics, no lock more); the sweep holds a copy's
//! `copy_lock` for at most 64 pages (4 MiB) at a time. A dropped page that is
//! written again costs one whole page copied and sent instead of the pieces
//! that changed (`VICTORY_TAKE_FINE`), and a page fault to bring it back.
//! What it saves: the cold part of the CPU sides, said on the RAM line.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{Arena, CARDED, CardCpu, GUARDED, PAGE, Shadow};

/// `VICTORY_COLD_SIDES=<seconds>` (2..=600; 0 or unset: off): how often the
/// sweep runs, and so how long a page goes untouched before it is given back
/// (between one and two periods).
pub(crate) fn cold_sides() -> Option<std::time::Duration> {
    static ON: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        let s: u64 = std::env::var("VICTORY_COLD_SIDES").ok()?.trim().parse().ok()?;
        (s > 0).then(|| s.clamp(2, 600))
    })
    .map(std::time::Duration::from_secs)
}

/// Bytes of CPU sides given back now; pages given back and taken back since
/// the start; sweeps.
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the RAM line: bytes of CPU sides given back now, pages given back so
/// far, pages taken back so far, sweeps so far.
pub(crate) fn cold_ram() -> [u64; 4] {
    [
        DROPPED.load(Ordering::Relaxed),
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed),
    ]
}

/// A bitmap of `pages` bits with the switch (in tests always), else empty.
pub(super) fn bits(pages: usize) -> Box<[AtomicU64]> {
    if cfg!(test) || cold_sides().is_some() {
        (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
    } else {
        Box::default()
    }
}

/// Starts the sweep's thread, once, with the switch.
pub(super) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let Some(every) = cold_sides() else {
        return;
    };
    STARTED.call_once(|| {
        tracing::info!(seconds = every.as_secs(), "CPU sides of copies in the card's memory given back while cold (VICTORY_COLD_SIDES)");
        let _ = std::thread::Builder::new().name("victory-cold-sides".into()).spawn(move || {
            loop {
                std::thread::sleep(every);
                sweep();
            }
        });
    });
}

/// One sweep over the copies in the card's memory.
fn sweep() {
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    let copies: Vec<std::sync::Weak<Shadow>> = CARDED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for weak in copies {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        shadow.cold_drop();
        // The last holder: let go as the copies are (after the card is done).
        if Arc::strong_count(&shadow) == 1 {
            crate::host::retire(shadow);
        }
    }
}

/// Gives the pages `[from, to)` (offsets of the CPU side) back to Windows:
/// their bytes are undefined from here on (zeros or what they were), and
/// they leave the working set.
fn give_back(data: *mut u8, from: usize, to: usize) {
    const KERNEL: usize = 4096;
    let (a, b) = ((data as usize + from).next_multiple_of(KERNEL), (data as usize + to) / KERNEL * KERNEL);
    if a >= b {
        return;
    }
    use windows_sys::Win32::System::Memory::{DiscardVirtualMemory, VirtualUnlock};
    // SAFETY: inside the CPU side's own allocation (`CardCpu::Private`), whose
    // pages nobody reads as a reference once marked dropped; the caller holds
    // the copy's `copy_lock`, under which the refreshes write it.
    unsafe {
        DiscardVirtualMemory(a as *mut _, b - a);
        // (Of pages not locked: out of the working set; fails by design.)
        VirtualUnlock(a as *const _, b - a);
    }
}

impl Shadow {
    /// The bytes of title memory page `i` (from `start`'s page) in the copy:
    /// title addresses `[lo, hi)`.
    fn page_span(&self, i: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let page = start / PAGE + i;
        ((page * PAGE).max(start), ((page + 1) * PAGE).min(end))
    }

    /// Whether page `i`'s CPU side was given back.
    pub(super) fn side_dropped(&self, i: usize) -> bool {
        self.dropped.get(i / 64).is_some_and(|w| w.load(Ordering::Acquire) >> (i % 64) & 1 != 0)
    }

    /// Page `i` was taken whole into the CPU side: it is held again.
    pub(super) fn side_taken_back(&self, i: usize) {
        let Some(word) = self.dropped.get(i / 64) else {
            return;
        };
        let bit = 1u64 << (i % 64);
        if word.load(Ordering::Relaxed) & bit != 0 && word.fetch_and(!bit, Ordering::AcqRel) & bit != 0 {
            let (lo, hi) = self.page_span(i);
            DROPPED.fetch_sub((hi - lo) as u64, Ordering::Relaxed);
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A refresh puts title bytes `[from, to)` (title addresses) into the
    /// CPU side: those pages are not swept this time.
    pub(super) fn note_recent(&self, from: usize, to: usize) {
        if self.recent.is_empty() || from >= to {
            return;
        }
        let base = self.start as usize / PAGE;
        for page in from / PAGE..=(to - 1) / PAGE {
            let Some(i) = page.checked_sub(base) else {
                continue;
            };
            if let Some(word) = self.recent.get(i / 64) {
                let bit = 1u64 << (i % 64);
                if word.load(Ordering::Relaxed) & bit == 0 {
                    word.fetch_or(bit, Ordering::Relaxed);
                }
            }
        }
    }

    /// The copy goes: its pages given back are no longer counted.
    pub(super) fn side_gone(&mut self) {
        for i in 0..self.dropped.len() * 64 {
            if self.side_dropped(i) {
                let (lo, hi) = self.page_span(i);
                DROPPED.fetch_sub(hi.saturating_sub(lo) as u64, Ordering::Relaxed);
            }
        }
    }

    /// Shaders are declared to write the copy. The first time, with pages
    /// of its CPU side given back: they are taken back from title memory and
    /// sent, before any landing compares the card's bytes with them.
    pub(super) fn mark_written(&self) {
        if self.written.swap(true, Ordering::AcqRel) || self.dropped.is_empty() {
            return;
        }
        let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..self.copied.len() {
            if self.side_dropped(i) {
                let (lo, hi) = self.page_span(i);
                if lo < hi {
                    self.copy(lo, hi);
                }
                self.side_taken_back(i);
            }
        }
    }

    /// Whether the sweep may give back pages of this copy's CPU side at all.
    fn cold_kind(&self) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        matches!(card.staging, CardCpu::Private { .. })
            && card.arena == Arena::No
            && !self.window
            && !self.mapped
            && self.place.is_none()
            && !self.dropped.is_empty()
            && !self.changes_only.load(Ordering::Relaxed)
    }

    /// The sweep, for this copy: pages taken before and not touched by a
    /// refresh since the last sweep are given back. Returns the bytes given
    /// back now.
    pub(super) fn cold_drop(&self) -> u64 {
        if !self.cold_kind() {
            return 0;
        }
        let Some(card) = &self.card else {
            return 0;
        };
        let start = self.start as usize;
        let mut given = 0u64;
        for w in 0..self.recent.len() {
            let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
            let recent = self.recent[w].swap(0, Ordering::Relaxed);
            // (Checked again with each word: shaders may come to write it.)
            let watched = self.watched.load(Ordering::Relaxed);
            if self.written.load(Ordering::Acquire)
                || card.before.get().is_some()
                || self.landing.load(Ordering::Acquire)
                || !(watched == 1 || watched == GUARDED)
            {
                continue;
            }
            let dropped = self.dropped[w].load(Ordering::Relaxed);
            let mut run: Option<(usize, usize)> = None;
            let mut newly = 0u64;
            for b in 0..64 {
                let i = w * 64 + b;
                let cold = i < self.copied.len()
                    && recent >> b & 1 == 0
                    && dropped >> b & 1 == 0
                    && self.copied[i].load(Ordering::Relaxed) != 0;
                if cold {
                    let (lo, hi) = self.page_span(i);
                    newly |= 1 << b;
                    given += (hi - lo) as u64;
                    match &mut run {
                        Some((_, end)) if *end == lo - start => *end = hi - start,
                        _ => {
                            if let Some((a, e)) = run.take() {
                                give_back(self.data, a, e);
                            }
                            run = Some((lo - start, hi - start));
                        }
                    }
                } else if let Some((a, e)) = run.take() {
                    give_back(self.data, a, e);
                }
            }
            if let Some((a, e)) = run {
                give_back(self.data, a, e);
            }
            if newly != 0 {
                self.dropped[w].fetch_or(newly, Ordering::Release);
                COUNTS[0].fetch_add(u64::from(newly.count_ones()), Ordering::Relaxed);
            }
        }
        DROPPED.fetch_add(given, Ordering::Relaxed);
        given
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Private memory of `len` bytes, committed.
    fn private(len: usize) -> *mut u8 {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: a plain allocation of our own, never freed in the test.
        unsafe { mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE).cast() }
    }

    /// Of `[at, at + len)`, the 4 KiB pages in the working set.
    fn resident(at: usize, len: usize) -> usize {
        use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut asked: Vec<[usize; 2]> = (0..len / 4096).map(|i| [at + i * 4096, 0]).collect();
        // SAFETY: our own process; entries of two words, as the call fills them in.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32) } != 0;
        assert!(ok);
        asked.iter().filter(|a| a[1] & 1 != 0).count()
    }

    /// A copy in the card's memory of title memory at `title` whose CPU side
    /// is private memory filled with title memory's bytes, every page taken.
    fn copy_of(title: usize, len: usize) -> Option<(Shadow, *mut u8)> {
        let (buffer, _) = crate::host::host()?.shared_buffer(4096)?;
        let data = private(len);
        // SAFETY: both `len` bytes, apart.
        unsafe { std::ptr::copy_nonoverlapping(title as *const u8, data, len) };
        let mut shadow = Shadow::new(buffer, data, 0, title as u64, len as u64);
        shadow.card = Some(super::super::Card {
            // (Never freed: `size` 0 makes no counter go wrong when it drops.)
            staging: CardCpu::Private { address: 0, size: 0 },
            before: std::sync::OnceLock::new(),
            before_lock: Mutex::new(()),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            me: std::sync::OnceLock::new(),
            size: len as u64,
            arena: Arena::No,
        });
        *shadow.watched.get_mut() = 1;
        for at in shadow.copied.iter() {
            at.store(1, Ordering::Relaxed);
        }
        Some((shadow, data))
    }

    /// Cold pages leave the working set and are marked; a page a refresh
    /// touched since the last sweep stays; shaders declared to write the
    /// copy take every page back from title memory and send it.
    #[test]
    fn cold_pages_go_and_come_back_when_shaders_write() {
        const LEN: usize = 8 * PAGE;
        let title = private(LEN);
        for i in 0..LEN {
            // SAFETY: inside the allocation.
            unsafe { *title.add(i) = (i / 4096) as u8 ^ 0x5a };
        }
        let Some((shadow, data)) = copy_of(title as usize, LEN) else {
            return;
        };
        assert_eq!(resident(data as usize, LEN), LEN / 4096);
        // Page 3 was refreshed since the last sweep.
        shadow.note_recent(title as usize + 3 * PAGE + 10, title as usize + 3 * PAGE + 20);
        let given = shadow.cold_drop();
        assert_eq!(given, 7 * PAGE as u64);
        assert!((0..8).all(|i| shadow.side_dropped(i) == (i != 3)));
        assert!(resident(data as usize, LEN) <= PAGE / 4096 + 2, "{}", resident(data as usize, LEN));
        // The next sweep takes page 3 too, and nothing twice.
        assert_eq!(shadow.cold_drop(), PAGE as u64);
        // Title memory changes; shaders come to write the copy.
        // SAFETY: inside the allocation.
        unsafe { *title.add(5 * PAGE + 7) = 0xee };
        shadow.mark_written();
        assert!((0..8).all(|i| !shadow.side_dropped(i)));
        // SAFETY: both `LEN` bytes.
        let (cpu, now) = unsafe { (std::slice::from_raw_parts(data, LEN), std::slice::from_raw_parts(title, LEN)) };
        assert!(cpu == now);
        let dirty = shadow.card.as_ref().unwrap().dirty.lock().unwrap().clone();
        assert_eq!(dirty.iter().map(|r| r.1 - r.0).sum::<usize>(), LEN);
        // Written copies are left alone.
        assert_eq!(shadow.cold_drop(), 0);
    }
}
