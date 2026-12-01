//! The title's writes into guarded view memory that do not go through a
//! fault that opens the block (`crate::watch`): its bytes are put in through
//! our own view of the same pages (`crate::inplace`), which no guard covers,
//! and the block is told as written (`crate::watch::put_beside`). The block
//! stays read-only, so neither this write nor the block's next taking changes
//! a protection.
//!
//! A change of protection is some 5 us in the game's process, one at a time
//! whoever asks; a frame had 590 write faults, and made as many blocks
//! read-only again (run faults-1). What faults is, by the time spent in it,
//! for a third the title's `memcpy`, and for most of the rest single stores
//! into objects that lie in memory some buffer's copy covers: a flag, a
//! reference count, the link of a free list.
//!
//! - [`import`]: the title's `memcpy`, `memmove` and `memset` are ours
//!   (`VICTORY_COPY_BESIDE=1`; off unless asked for). They look at the bits
//!   of the blocks they write and go to the runtime's own, but for the parts
//!   that lie in guarded blocks.
//! - [`store`]: a store that faults is done here, and the thread goes on
//!   behind it (`VICTORY_STORE_BESIDE=1`; off unless asked for). Nothing of
//!   the title's code is known ahead: the instruction is read where it
//!   faulted, and one that is not understood opens the block as before. So
//!   does a block's fifth store since it was taken, and one at a place in the
//!   code most of whose blocks come to that ([`SITES`]): code that fills a
//!   block would fault at every store.

mod decode;

use crate::watch::Beside;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Diagnostics, since the start: copies of the title's that put bytes beside
/// the guards, blocks they did so in, blocks they opened instead; stores done
/// beside the guards, faulting stores not understood, and blocks opened
/// because too many came; stores and parts of copies that left the memory as
/// it was, and were not made; descriptors copied onto themselves.
pub(crate) static DONE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn add(what: usize) {
    DONE[what].fetch_add(1, Relaxed);
}

fn copies_on() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_COPY_BESIDE")
}

fn stores_on() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_STORE_BESIDE")
}

#[cfg(test)]
thread_local! {
    /// Both, for this thread's writes.
    pub(crate) static ON_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The runtime's own `memcpy`, `memmove` and `memset`.
static REAL: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

type Copy = unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8;
type Set = unsafe extern "system-unwind" fn(*mut u8, i32, usize) -> *mut u8;

/// What the title's import of `name`, which the host has at `address`, is
/// bound to.
pub fn import(name: &str, address: usize) -> usize {
    let (which, ours) = match name {
        "memcpy" => (0, copy as *const () as usize),
        "memmove" => (1, shift as *const () as usize),
        "memset" => (2, set as *const () as usize),
        _ => return address,
    };
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    let on = crate::ab::bit("VICTORY_COPY_BESIDE").is_some() || copies_on();
    #[cfg(not(any(feature = "diagnostics", feature = "ab")))]
    let on = copies_on();
    if !on {
        return address;
    }
    REAL[which].store(address, Relaxed);
    ours
}

#[cfg(test)]
pub(crate) fn copy_for_test(real: usize) -> usize {
    REAL[0].store(real, Relaxed);
    copy as *const () as usize
}

/// The most a block takes of copies beside its guard before it is opened; a
/// store counts as [`A_STORE`].
pub(crate) const MOST: u32 = 32;

/// [`MOST`], or `VICTORY_BESIDE_MOST=<n>` (in the same units: 8 is one store). A block that a
/// flag loop of the title's writes a few times between each guarding (`or byte [obj+0x31], 0x80`
/// over a list, ~1,000 faults a frame on the CPU-only view, run 80) is opened sooner, and kept
/// open by `VICTORY_GUARD_HOT`. Diagnostics: `VICTORY_AB=<s>,VICTORY_BESIDE_MOST` switches
/// between it (8 when not given) and [`MOST`] while the title runs.
pub(crate) fn most() -> u32 {
    #[cfg(test)]
    {
        MOST
    }
    #[cfg(not(test))]
    {
        static GIVEN: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let given = *GIVEN.get_or_init(|| std::env::var("VICTORY_BESIDE_MOST").ok().and_then(|v| v.trim().parse().ok()));
        #[cfg(any(feature = "diagnostics", feature = "ab"))]
        {
            static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
            if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_BESIDE_MOST")) {
                return if crate::ab::on(bit) { given.unwrap_or(A_STORE) } else { MOST };
            }
        }
        given.unwrap_or(MOST)
    }
}
const A_STORE: u32 = 8;

unsafe extern "system-unwind" fn copy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's copy, as it asked for it, by the function it asked.
    unsafe { copied(to, from, n, REAL[0].load(Relaxed)) }
}

unsafe extern "system-unwind" fn shift(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: as above.
    unsafe { copied(to, from, n, REAL[1].load(Relaxed)) }
}

/// # Safety
/// `real` copies as `memcpy` (or `memmove`) does, `to`, `from` and `n` are
/// the title's.
#[inline]
unsafe fn copied(to: *mut u8, from: *const u8, n: usize, real: usize) -> *mut u8 {
    // SAFETY: the host's function, noted by `import` before the title ran.
    let real: Copy = unsafe { std::mem::transmute(real) };
    if n == 0 || !crate::watch::guards_any(to as usize, n) || !copies_on() || overlap(to as usize, from as usize, n) {
        // SAFETY: by the caller.
        return unsafe { real(to, from, n) };
    }
    let same = |at: usize, offset: usize, len: usize| {
        // SAFETY: both are the title's, the one read-only by our hand, the other read by it next.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) == std::slice::from_raw_parts(from.add(offset), len) }
    };
    in_pieces(to as usize, n, same, |at, offset, len| {
        // SAFETY: a part of what the title asked for; or the same bytes at
        // our view of the pages.
        unsafe { real(at as *mut u8, from.add(offset), len) };
    });
    to
}

unsafe extern "system-unwind" fn set(to: *mut u8, byte: i32, n: usize) -> *mut u8 {
    // SAFETY: as in `copied`.
    let real: Set = unsafe { std::mem::transmute(REAL[2].load(Relaxed)) };
    if n == 0 || !crate::watch::guards_any(to as usize, n) || !copies_on() {
        // SAFETY: the title's, as it asked for it.
        return unsafe { real(to, byte, n) };
    }
    let same = |at: usize, _: usize, len: usize| {
        // SAFETY: the title's, read-only by our hand.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) }.iter().all(|&there| there == byte as u8)
    };
    in_pieces(to as usize, n, same, |at, _, len| {
        // SAFETY: as in `copied`.
        unsafe { real(at as *mut u8, byte, len) };
    });
    to
}

/// Bytes of the title's that we put into its memory for it (a descriptor it
/// has copied): as a copy of its own, but what is there already is never
/// written (`VICTORY_SAME_RECORDS=0`: always).
///
/// # Safety
/// `[from, from + n)` and `[to, to + n)` are the title's.
pub(crate) unsafe fn put(to: *mut u8, from: *const u8, n: usize) {
    // SAFETY: by the caller.
    unsafe {
        let there = || std::slice::from_raw_parts(to.cast_const(), n) == std::slice::from_raw_parts(from, n);
        if crate::toggled!("VICTORY_SAME_RECORDS") && there() {
            add(8);
            return;
        }
        if n == 0 || !copies_on() || !crate::watch::guards_any(to as usize, n) || overlap(to as usize, from as usize, n) {
            std::ptr::copy(from, to, n);
            return;
        }
        in_pieces(to as usize, n, |_, _, _| false, |at, offset, len| std::ptr::copy_nonoverlapping(from.add(offset), at as *mut u8, len));
    }
}

/// Whether the two ranges meet, if only in a block (of which only one might
/// be written at another address).
fn overlap(to: usize, from: usize, n: usize) -> bool {
    const BLOCK: usize = crate::watch::PAGE;
    let (first, last) = (to / BLOCK * BLOCK, to.saturating_add(n).next_multiple_of(BLOCK));
    from < last && first < from.saturating_add(n)
}

/// Does `[to, to + n)` block by block: `put(at, offset, len)` with the
/// address to write at, the title's or ours.
///
/// What is there already (`same`, of a part in one guarded block) is not
/// written.
fn in_pieces(to: usize, n: usize, same: impl Fn(usize, usize, usize) -> bool, put: impl Fn(usize, usize, usize)) {
    const BLOCK: usize = crate::watch::PAGE;
    add(0);
    let mut offset = 0;
    while offset < n {
        let at = to + offset;
        let len = (BLOCK - at % BLOCK).min(n - offset);
        if crate::watch::guards_any(at, len) {
            if same(at, offset, len) {
                add(7);
                offset += len;
                continue;
            }
            match crate::watch::put_beside(at / BLOCK, 1, |delta| put(at.wrapping_add(delta), offset, len)) {
                Beside::Done => {
                    add(1);
                    offset += len;
                    continue;
                }
                // Opened with no fault: the next copies here are plain ones.
                _ => crate::watch::opened_for_writing(at),
            }
            add(2);
        }
        put(at, offset, len);
        offset += len;
    }
}

/// Places of the title's code whose stores faulted, by a hash of the address:
/// the stores done beside the guards (the low half) and the blocks that had
/// too many of them (the high half).
static SITES: [AtomicU64; 1 << 10] = [const { AtomicU64::new(0) }; 1 << 10];

fn site(rip: usize) -> &'static AtomicU64 {
    &SITES[(rip as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> 54 & 1023]
}

/// Whether a site's stores come one to a block, as far as is known.
fn sparse(counts: u64) -> bool {
    let (done, full) = (counts & 0xffff_ffff, counts >> 32);
    full < 4 || full * 12 < done
}

/// Faulting stores by their place in the title's code: the place, and how
/// many left the memory as it was (the low half) or did not (the high one).
static LEARNED: [(AtomicUsize, AtomicU64); 1 << 9] = [const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 1 << 9];

/// A store at `rip` would leave the memory as it is, or not. With
/// `VICTORY_WRITE_SITES=<file>`, a place that can be made to look first
/// (`can_look`) and mostly left it is written into that file, for the next
/// start (`victory_loader::write_sites`).
fn learn(rip: usize, same: bool, can_look: bool) {
    let slot = &LEARNED[(rip as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> 55 & 511];
    let there = slot.0.compare_exchange(0, rip, Relaxed, Relaxed).unwrap_or_else(|there| there);
    if there != 0 && there != rip {
        return;
    }
    let counts = slot.1.fetch_add(if same { 1 } else { 1 << 32 }, Relaxed);
    let (stayed, changed) = (counts & 0xffff_ffff, counts >> 32);
    if !same || !can_look || stayed != 256 || changed * 4 > stayed {
        return;
    }
    let Some(file) = std::env::var_os("VICTORY_WRITE_SITES") else {
        return;
    };
    // (Not here, under a fault of the title's.)
    std::thread::spawn(move || {
        let Some((image, offset)) = place(rip) else {
            return;
        };
        use std::io::Write;
        let line = format!("{image} {offset:x}\n");
        let known = std::fs::read_to_string(&file).unwrap_or_default();
        if known.lines().any(|l| l.starts_with(line.trim_end())) {
            return;
        }
        if let Ok(mut file) = std::fs::OpenOptions::new().append(true).create(true).open(&file) {
            let _ = file.write_all(line.as_bytes());
        }
        tracing::info!(image, offset = format_args!("{offset:#x}"), stayed, changed, "a write of the title's that mostly changes nothing, noted");
    });
}

/// The file name of the image `address` is in, and where in it.
pub(crate) fn place(address: usize) -> Option<(String, usize)> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    const FLAGS: u32 = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    let mut module = std::ptr::null_mut();
    let mut name = [0u16; 1024];
    // SAFETY: an address, and room for the answers.
    let n = unsafe {
        if GetModuleHandleExW(FLAGS, address as *const u16, &mut module) == 0 {
            return None;
        }
        GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32)
    } as usize;
    let path = String::from_utf16_lossy(&name[..n]);
    let file = path.rsplit(['\\', '/']).next()?.to_owned();
    (!file.is_empty()).then(|| (file, address - module as usize))
}

/// The places with the most faulting stores, for the log: offset in its
/// image, how many left the memory as it was, how many did not.
#[cfg(feature = "diagnostics")]
pub(crate) fn busiest() -> String {
    let mut all: Vec<(u64, u64, usize)> = LEARNED
        .iter()
        .map(|(rip, counts)| (counts.load(Relaxed), rip.load(Relaxed)))
        .filter(|s| s.1 != 0)
        .map(|(counts, rip)| (counts & 0xffff_ffff, counts >> 32, rip))
        .collect();
    all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0 + s.1));
    let of = |&(stayed, changed, rip): &(u64, u64, usize)| {
        let (image, offset) = place(rip).unwrap_or_default();
        format!("{}+{offset:x} {stayed}/{changed}", image.chars().skip(14).take(4).collect::<String>())
    };
    all.iter().take(16).map(of).collect::<Vec<_>>().join(", ")
}

/// Why a faulting store was not done beside the guards, for the diagnostics.
/// The first five and the last one are what [`DONE`] counts as not
/// understood; `Full` it counts as blocks opened for too many stores;
/// `Filling` and `Cannot` it does not count.
#[derive(Clone, Copy)]
enum Fell {
    /// The instruction's bytes could not be read.
    Unread,
    /// The bytes are no store the decoder knows.
    Undecoded,
    /// The address the decoder found does not hold the faulting byte.
    Elsewhere,
    /// The store goes across the end of a block.
    Across,
    /// Its place in the code fills blocks ([`sparse`]).
    Filling,
    /// The block has had its share of stores beside the guard.
    Full,
    /// `crate::watch::put_beside` could not put it there (why: its own
    /// counts, `crate::watch::CANNOT`).
    Cannot,
    /// Decoded, but not done: a locked one that is not aligned, or a string
    /// whose source could not be read.
    NotDone,
}

#[inline]
fn fell(why: Fell, code: &[u8; 16]) {
    #[cfg(feature = "diagnostics")]
    fallbacks::note(why, code);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (why, code);
}

/// Diagnostics of the stores that were not done beside the guards: how many
/// for each reason, and of those the decoder did not know, the forms most
/// seen. Lock-free and with no allocation where it counts, which is in the
/// fault handler.
#[cfg(feature = "diagnostics")]
mod fallbacks {
    use super::{Fell, shown, signature};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Since the start, by [`Fell`].
    static WHY: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

    /// A form of instruction the decoder did not know: its signature
    /// ([`signature`]; 0 for a free place), how often, and the 16 bytes the
    /// first one found had.
    struct Form {
        key: AtomicU64,
        count: AtomicU64,
        bytes: [AtomicU64; 2],
    }

    const FORMS: usize = 128;
    static TABLE: [Form; FORMS] =
        [const { Form { key: AtomicU64::new(0), count: AtomicU64::new(0), bytes: [AtomicU64::new(0), AtomicU64::new(0)] } }; FORMS];
    /// Those of forms that found no place.
    static LOST: AtomicU64 = AtomicU64::new(0);

    pub(super) fn note(why: Fell, code: &[u8; 16]) {
        WHY[why as usize].fetch_add(1, Relaxed);
        if !matches!(why, Fell::Undecoded) {
            return;
        }
        let key = signature(code);
        let first = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 57) as usize;
        for probe in 0..8 {
            let form = &TABLE[(first + probe) % FORMS];
            let there = match form.key.compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => {
                    let half = |at: usize| u64::from_le_bytes(code[at..at + 8].try_into().expect("eight bytes"));
                    form.bytes[0].store(half(0), Relaxed);
                    form.bytes[1].store(half(8), Relaxed);
                    key
                }
                Err(there) => there,
            };
            if there == key {
                form.count.fetch_add(1, Relaxed);
                return;
            }
        }
        LOST.fetch_add(1, Relaxed);
    }

    /// For the log: the counts by reason, and the forms not decoded most
    /// seen (the first `most`).
    pub(crate) fn line(most: usize) -> String {
        let why = WHY.each_ref().map(|w| w.load(Relaxed));
        let [off, unguarded, mapping, no_view, opening] = crate::watch::CANNOT.each_ref().map(|w| w.load(Relaxed));
        let mut forms: Vec<(u64, u64, [u64; 2])> = TABLE
            .iter()
            .map(|f| (f.key.load(Relaxed), f.count.load(Relaxed), [f.bytes[0].load(Relaxed), f.bytes[1].load(Relaxed)]))
            .filter(|f| f.0 != 0)
            .collect();
        forms.sort_unstable_by_key(|f| std::cmp::Reverse(f.1));
        let forms = forms
            .iter()
            .take(most)
            .map(|(key, count, bytes)| {
                let bytes: String = bytes.iter().flat_map(|half| half.to_le_bytes()).map(|b| format!("{b:02x}")).collect();
                format!("{} x{count} [{bytes}]", shown(*key))
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{} code not read, {} not decoded, {} at another address than the fault's, {} across two blocks, \
             {} decoded but not done (locked and not aligned, or a source not read); \
             {} at places in the code that fill blocks, {} blocks with their share; \
             {} not put beside (put_beside: {off} switched off, {unguarded} not guarded, {mapping} a mapping changing, {no_view} no view beside, {opening} being opened by an unlocked fault); \
             not decoded, by form ({} others found no place): {forms}",
            why[Fell::Unread as usize],
            why[Fell::Undecoded as usize],
            why[Fell::Elsewhere as usize],
            why[Fell::Across as usize],
            why[Fell::NotDone as usize],
            why[Fell::Filling as usize],
            why[Fell::Full as usize],
            why[Fell::Cannot as usize],
            LOST.load(Relaxed),
        )
    }
}

/// The prefixes and opcode bytes of the instruction at the start of
/// `code`, but what names registers (REX but its W bit, VEX but its map,
/// W, L and implied prefix), and the ModRM byte's reg field, which picks
/// the operation for some opcodes. The low seven bytes hold the first
/// seven of those bytes; bits 56 to 58 how many there are; bit 62 says
/// there is a reg field, bits 59 to 61 hold it.
#[cfg(any(test, feature = "diagnostics"))]
fn signature(code: &[u8; 16]) -> u64 {
    let at = |k: usize| code.get(k).copied().unwrap_or(0);
    let (mut sig, mut n) = ([0u8; 8], 0);
    let mut push = |byte: u8| {
        if n < 7 {
            sig[n] = byte;
            n += 1;
        }
    };
    let mut i = 0;
    while i < 14 && matches!(at(i), 0xf0 | 0xf2 | 0xf3 | 0x66 | 0x67 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65) {
        push(at(i));
        i += 1;
    }
    if at(i) & 0xf0 == 0x40 {
        push(at(i) & 0x48);
        i += 1;
    }
    let modrm = match at(i) {
        0xc5 => {
            push(0xc5);
            push(at(i + 1) & 0x07);
            push(at(i + 2));
            i += 3;
            true
        }
        0xc4 => {
            push(0xc4);
            push(at(i + 1) & 0x1f);
            push(at(i + 2) & 0x87);
            push(at(i + 3));
            i += 4;
            true
        }
        0x0f => {
            push(0x0f);
            if matches!(at(i + 1), 0x38 | 0x3a) {
                push(at(i + 1));
                push(at(i + 2));
                i += 3;
            } else {
                push(at(i + 1));
                i += 2;
            }
            true
        }
        // (The string and absolute moves have none.)
        op => {
            push(op);
            i += 1;
            !(0xa0..=0xaf).contains(&op)
        }
    };
    let reg = if modrm { (8 | u64::from(at(i) >> 3 & 7)) << 59 } else { 0 };
    u64::from_le_bytes(sig) | (n as u64) << 56 | reg
}

/// A signature as hex bytes, and `/reg`.
#[cfg(any(test, feature = "diagnostics"))]
fn shown(key: u64) -> String {
    let n = (key >> 56 & 7) as usize;
    let mut s = key.to_le_bytes()[..n].iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ");
    if key >> 62 & 1 != 0 {
        s += &format!(" /{}", key >> 59 & 7);
    }
    s
}

/// The stores not done beside the guards, for the log (see [`fallbacks`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn fallback_line() -> String {
    fallbacks::line(24)
}

/// Does the store that faulted at `at`, a byte of a guarded block, beside the
/// guards; `false` if it is to open the block (and nothing was done).
pub(crate) fn store(context: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, at: usize) -> bool {
    if !stores_on() {
        return false;
    }
    let rip = context.Rip as usize;
    let site = site(rip);
    let counts = site.load(Relaxed);
    // (16 bytes for the diagnostics' table; an instruction has 15 at most.)
    let mut code = [0u8; 16];
    // (To the end of the page if the next is not there.)
    let left = 4096 - rip % 4096;
    let there = crate::host::read_into(rip as *const u8, &mut code) || {
        let n = left.min(16);
        n < 16 && crate::host::read_into(rip as *const u8, &mut code[..n])
    };
    if !there {
        fell(Fell::Unread, &code);
        add(4);
        return false;
    }
    let Some(store) = decode::store(&code, context) else {
        fell(Fell::Undecoded, &code);
        add(4);
        return false;
    };
    const BLOCK: usize = crate::watch::PAGE;
    let end = store.at.wrapping_add(store.size);
    if !(store.at..end).contains(&at) {
        fell(Fell::Elsewhere, &code);
        add(4);
        return false;
    }
    if store.at / BLOCK != (end - 1) / BLOCK {
        fell(Fell::Across, &code);
        add(4);
        return false;
    }
    // SAFETY: a guarded block's, which can be read.
    if let Some((same, flags)) = unsafe { store.same(context) } {
        learn(rip, same, store.can_look(&code));
        if same && crate::watch::nothing_put(store.at / BLOCK) {
            context.EFlags = flags;
            context.Rip += store.len as u64;
            add(6);
            return true;
        }
    }
    if !sparse(counts) {
        fell(Fell::Filling, &code);
        // Looked at anew some time.
        if site.fetch_add(1 << 32, Relaxed) >> 32 > 4096 {
            site.store(0, Relaxed);
        }
        return false;
    }
    let mut done = None;
    let put = crate::watch::put_beside(store.at / BLOCK, A_STORE, |delta| {
        // SAFETY: the bytes the title is storing to, at our view of them.
        done = unsafe { store.run(context, store.at.wrapping_add(delta)) };
    });
    if put != Beside::Done {
        if put == Beside::Full {
            fell(Fell::Full, &code);
            site.fetch_add(1 << 32, Relaxed);
            add(5);
        } else {
            fell(Fell::Cannot, &code);
        }
        return false;
    }
    let Some(advance) = done else {
        // (A locked one that is not aligned, or a string whose source could
        // not be read: told as written for nothing.)
        fell(Fell::NotDone, &code);
        add(4);
        return false;
    };
    context.Rip += advance as u64;
    site.fetch_add(1, Relaxed);
    add(3);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Stored, rip, at / BLOCK, 0);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_that_fill_blocks_are_told_from_others() {
        assert!(sparse(0) && sparse(1000) && sparse(3 << 32));
        assert!(!sparse(4 << 32 | 16) && sparse(4 << 32 | 60));
    }

    /// Forms are told apart by prefixes, opcode and reg field, not by the
    /// registers or the address.
    #[test]
    fn forms_not_understood_are_told_by_their_signature() {
        let of = |bytes: &[u8]| {
            let mut code = [0xcc; 16];
            code[..bytes.len()].copy_from_slice(bytes);
            shown(signature(&code))
        };
        // rep movsb; rep stosq (no ModRM byte)
        assert_eq!(of(&[0xf3, 0xa4]), "f3 a4");
        assert_eq!(of(&[0xf3, 0x48, 0xab]), "f3 48 ab");
        // shl dword [rcx], 1 and [r9+8], with REX.B: the same form.
        assert_eq!(of(&[0xd1, 0x21]), "d1 /4");
        assert_eq!(of(&[0x41, 0xd1, 0x61, 8]), "40 d1 /4");
        // vextractf128 [rax], ymm1, 1 and with ymm9: the same form.
        assert_eq!(of(&[0xc4, 0xe3, 0x7d, 0x19, 0x08, 1]), "c4 03 05 19 /1");
        assert_eq!(of(&[0xc4, 0x63, 0x7d, 0x19, 0x08, 1]), "c4 03 05 19 /1");
        // cmpxchg16b [rdi]; pextrd [rax], xmm0, 1
        assert_eq!(of(&[0xf0, 0x48, 0x0f, 0xc7, 0x0f]), "f0 48 0f c7 /1");
        assert_eq!(of(&[0x66, 0x0f, 0x3a, 0x16, 0x00, 1]), "66 0f 3a 16 /0");
    }

    #[test]
    fn copies_that_meet_are_left_to_the_runtime() {
        const B: usize = crate::watch::PAGE;
        assert!(overlap(10 * B + 5, 10 * B + 900, 8), "in one block");
        assert!(!overlap(10 * B + 5, 12 * B, 8) && !overlap(10 * B, 9 * B, B));
        assert!(overlap(10 * B, 9 * B, B + 1));
    }
}
