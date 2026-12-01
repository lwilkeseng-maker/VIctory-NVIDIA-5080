//! Whose the blocks of our own heap are: the process's allocator, with a
//! count of the blocks alive by size and by the place that made them
//! (`VICTORY_HEAP_SITES`, off by default), and a trim of the system's heaps
//! (`VICTORY_HEAP_TRIM_S`, off by default).
//!
//! The memory map says "process heap segments" hold some 3 GB in the city
//! (2026-11-30: five reservations of 1 GB, 1.6 million blocks, 1.4 GB of it
//! in blocks of a megabyte and less), and the diagnostics builds' counters
//! (`crate::copystat`, "our own allocations") say how much of that is the
//! Rust code's, by four sizes. Neither says which code holds it, so there
//! was nothing to shrink by reading alone. This names it, in the builds
//! people play:
//!
//! - **By size.** Every block made and released is counted in one of 28
//!   classes (powers of two from 16 bytes to a gigabyte and more): bytes and
//!   blocks alive, and blocks made since the start (the rate of making them
//!   is CPU time, and says which class a per-frame allocation is in).
//! - **By place.** One block in about every 256 KiB a thread allocates
//!   (`VICTORY_HEAP_SITES=<KiB>`, 16 and more, sets another step; a block as
//!   big as the step is always taken) has the stack that made it written
//!   down (the system's frame walk: no symbols, no allocation, a microsecond
//!   or two), and stands for a step's bytes until it is released. Summed by
//!   stack these say, to within the sampling, how many bytes each place
//!   holds alive now and how many it made since the last line. The line
//!   names the twelve places that hold most and the six that made most.
//!
//! The line `our heap:` comes with `RAM by pool:` every ten seconds, from
//! that line's thread; names are looked up there (the system's symbol
//! library, with the program's symbol file beside it; without one a place
//! is its module and offset).
//!
//! What it costs. **Off** (the default): the allocator reads one byte that
//! says so, per allocation and per release, and calls the system's heap as
//! the standard library's own allocator does; nothing else is touched (the
//! tables below are zero pages that are never read, so they take no
//! memory). **On**: three additions per allocation in a set of counters of
//! the thread's own cache line group, a read of one cache line of the
//! table of sampled blocks per release, and the frame walk once a step.
//! Diagnostics builds count their four sizes as before, whatever the switch.
//!
//! `VICTORY_HEAP_TRIM_S=<seconds>` (5 and more; off): a thread of its own
//! asks the system every so often to give back what its heaps keep free and
//! cached (`HeapOptimizeResources`, all heaps of the process: ours, the
//! graphics runtime's and the driver's), and says in the log what the
//! private working set was before and after. The system holds each heap's
//! lock while it works on it, so an allocation on a frame's thread may wait
//! for it: that is why it is off, and to be measured before it is not.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicU64, AtomicUsize};

/// Not asked yet, off, on.
static STATE: AtomicU8 = AtomicU8::new(0);
/// One block is taken in about this many bytes a thread allocates.
static STEP: AtomicUsize = AtomicUsize::new(256 << 10);

/// Whether blocks are counted by size and place (`VICTORY_HEAP_SITES`).
#[inline]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => asked(),
    }
}

/// Reads the switch, the first time the allocator runs: before anything
/// else of ours, so every block alive later was counted when it was made.
#[cold]
fn asked() -> bool {
    let mut value = [0u16; 16];
    // SAFETY: a name that ends in zero and a buffer of the length said; the
    // call allocates nothing (the allocator is what asks).
    let n = unsafe {
        windows_sys::Win32::System::Environment::GetEnvironmentVariableW(
            windows_sys::w!("VICTORY_HEAP_SITES"),
            value.as_mut_ptr(),
            value.len() as u32,
        )
    } as usize;
    let step = if n == 0 || n >= value.len() { None } else { step_of(&value[..n]) };
    if let Some(step) = step {
        STEP.store(step, Relaxed);
    }
    STATE.store(if step.is_some() { 2 } else { 1 }, Relaxed);
    step.is_some()
}

/// The step in bytes for the switch's value: `1` is 256 KiB, a number from
/// 16 on is that many KiB (at most a gigabyte), anything else is off.
fn step_of(value: &[u16]) -> Option<usize> {
    let mut n = 0usize;
    for &c in value {
        let digit = (c as u8 as char).to_digit(10).filter(|_| c < 128)?;
        n = n.checked_mul(10)?.checked_add(digit as usize)?;
    }
    match n {
        1 => Some(256 << 10),
        16..=1_048_576 => Some(n << 10),
        _ => None,
    }
}

/// The size classes: a block of `2^(4 + i)` bytes to under twice that is in
/// class `i`; smaller ones in class 0, a gigabyte and more in the last.
const CLASSES: usize = 28;

fn class_of(size: usize) -> usize {
    ((size | 1).ilog2() as usize).clamp(4, CLASSES + 3) - 4
}

/// A set of counters: bytes alive, blocks alive and blocks made, by class.
/// A block made by one thread and released by another leaves one set below
/// zero and another above: the sums are right.
#[repr(align(64))]
struct Counts([AtomicU64; 3 * CLASSES]);

const SETS: usize = 32;
static COUNTS: [Counts; SETS] = [const { Counts([const { AtomicU64::new(0) }; 3 * CLASSES]) }; SETS];

thread_local! {
    /// This thread's set (`usize::MAX`: none yet).
    static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// The bytes this thread may still allocate before a block is taken.
    static LEFT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// This thread's set. (Nothing here allocates: the allocator asks.)
#[inline]
fn set() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    MINE.try_with(|mine| {
        if mine.get() == usize::MAX {
            mine.set(NEXT.fetch_add(1, Relaxed) % SETS);
        }
        mine.get()
    })
    .unwrap_or(0)
}

/// Counter `i` of class `class`, all sets together.
fn counted(i: usize, class: usize) -> u64 {
    COUNTS.iter().fold(0u64, |sum, c| sum.wrapping_add(c.0[i * CLASSES + class].load(Relaxed)))
}

/// Our own allocations alive, bytes and blocks, with the switch on.
pub(crate) fn alive() -> Option<[u64; 2]> {
    on().then(|| {
        [0, 1].map(|i| (0..CLASSES).map(|class| counted(i, class)).fold(0u64, u64::wrapping_add))
    })
}

/// Whether a block of `size` bytes is taken, for a thread that had `left`
/// bytes to go, and what it has to go after it.
fn due(left: usize, size: usize, step: usize) -> (bool, usize) {
    if size >= left { (true, step) } else { (false, left - size) }
}

/// The frames written down per place.
const DEPTH: usize = 16;
/// Frames of the allocator itself, left out of the walk.
const SKIP: u32 = 2;

/// A place that made blocks: its stack (by its hash, 0: free), what the
/// blocks taken there stand for alive (bytes and blocks) and ever.
struct Site {
    key: AtomicU64,
    frames: [AtomicUsize; DEPTH],
    bytes: AtomicI64,
    blocks: AtomicI64,
    ever: AtomicU64,
}

const SITES: usize = 4096;
/// The places; entry 0 holds what found no entry of its own.
static PLACES: [Site; SITES] = [const {
    Site {
        key: AtomicU64::new(0),
        frames: [const { AtomicUsize::new(0) }; DEPTH],
        bytes: AtomicI64::new(0),
        blocks: AtomicI64::new(0),
        ever: AtomicU64::new(0),
    }
}; SITES];

/// The blocks taken and alive: where each is, eight to a line of cache, a
/// block in the line its address says; and beside each its place (upper 16
/// bits) and the bytes it stands for.
const LINES: usize = 1 << 15;
#[repr(align(64))]
struct Line([AtomicUsize; 8]);
#[repr(align(64))]
struct Notes([AtomicU64; 8]);
static TAKEN: [Line; LINES] = [const { Line([const { AtomicUsize::new(0) }; 8]) }; LINES];
static NOTES: [Notes; LINES] = [const { Notes([const { AtomicU64::new(0) }; 8]) }; LINES];
/// Blocks taken that found their line full: not counted anywhere.
static FULL: AtomicU64 = AtomicU64::new(0);

const WEIGHT: u64 = (1 << 48) - 1;

fn line_of(at: usize) -> usize {
    ((at as u64 >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - LINES.trailing_zeros())) as usize
}

/// The place of a stack: its entry, made if there is room near where its
/// hash says, else entry 0.
fn place_of(frames: &[usize; DEPTH]) -> usize {
    let mut key = 0xcbf2_9ce4_8422_2325u64;
    for &f in frames {
        key = (key ^ f as u64).wrapping_mul(0x0000_0100_0000_01b3);
        key ^= key >> 29;
    }
    let key = key.max(1);
    for probe in 0..64 {
        let i = 1 + (key as usize).wrapping_add(probe) % (SITES - 1);
        let site = &PLACES[i];
        match site.key.compare_exchange(0, key, Relaxed, Relaxed) {
            Ok(_) => {
                for (to, &from) in site.frames.iter().zip(frames) {
                    to.store(from, Relaxed);
                }
                return i;
            }
            Err(held) if held == key => return i,
            Err(_) => {}
        }
    }
    0
}

/// The block at `at` of `size` bytes, made from the stack `frames`, is
/// taken: it stands for `weight` bytes of its place until it is released.
fn take(at: usize, weight: u64, frames: &[usize; DEPTH]) {
    let line = line_of(at);
    for (slot, note) in TAKEN[line].0.iter().zip(&NOTES[line].0) {
        if slot.compare_exchange(0, at, Relaxed, Relaxed).is_ok() {
            let place = place_of(frames);
            let weight = weight.min(WEIGHT);
            // (Read only by the release of this block, which comes later.)
            note.store((place as u64) << 48 | weight, Relaxed);
            let site = &PLACES[place];
            site.bytes.fetch_add(weight as i64, Relaxed);
            site.blocks.fetch_add(1, Relaxed);
            site.ever.fetch_add(weight, Relaxed);
            return;
        }
    }
    FULL.fetch_add(1, Relaxed);
}

/// The block at `at` is released: if it was taken, its place holds that
/// much less.
#[inline]
fn let_go(at: usize) {
    let line = line_of(at);
    for (slot, note) in TAKEN[line].0.iter().zip(&NOTES[line].0) {
        if slot.load(Relaxed) == at {
            let noted = note.load(Relaxed);
            if slot.compare_exchange(at, 0, Relaxed, Relaxed).is_ok() {
                let site = &PLACES[(noted >> 48) as usize % SITES];
                site.bytes.fetch_sub((noted & WEIGHT) as i64, Relaxed);
                site.blocks.fetch_sub(1, Relaxed);
            }
            return;
        }
    }
}

/// A block of `size` bytes was made at `at` (the switch is on).
#[inline]
fn made(at: *mut u8, size: usize) {
    let class = class_of(size);
    let counts = &COUNTS[set()].0;
    counts[class].fetch_add(size as u64, Relaxed);
    counts[CLASSES + class].fetch_add(1, Relaxed);
    counts[2 * CLASSES + class].fetch_add(1, Relaxed);
    let step = STEP.load(Relaxed);
    let taken = LEFT
        .try_with(|left| {
            let (taken, now) = due(left.get(), size, step);
            left.set(now);
            taken
        })
        .unwrap_or(false);
    if taken {
        walked(at, size, step);
    }
}

/// Takes the block at `at` with the stack of its making.
#[cold]
#[inline(never)]
fn walked(at: *mut u8, size: usize, step: usize) {
    let mut frames = [0usize; DEPTH];
    // SAFETY: room for `DEPTH` frames; the walk reads this thread's stack
    // and the modules' unwind tables, and allocates nothing.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            SKIP,
            DEPTH as u32,
            frames.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        );
    }
    take(at as usize, size.max(step) as u64, &frames);
}

/// A block of `size` bytes at `at` was released (the switch is on).
#[inline]
fn gone(at: *mut u8, size: usize) {
    let class = class_of(size);
    let counts = &COUNTS[set()].0;
    counts[class].fetch_sub(size as u64, Relaxed);
    counts[CLASSES + class].fetch_sub(1, Relaxed);
    let_go(at as usize);
}

/// The system's allocator, with the counts beside it (see the module's
/// doc for what each build and switch pays).
pub(crate) struct Heap;

// SAFETY: every call goes to the system's allocator unchanged; only
// counters are kept beside it, and none of them allocates.
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { System.alloc(layout) };
        if !at.is_null() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::block(at, layout.size(), true);
            if on() {
                made(at, layout.size());
            }
        }
        at
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { System.alloc_zeroed(layout) };
        if !at.is_null() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::block(at, layout.size(), true);
            if on() {
                made(at, layout.size());
            }
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::block(at, layout.size(), false);
        if on() {
            gone(at, layout.size());
        }
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(at, layout) };
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let counts = on();
        // (Before the system may hand the old place to another thread.)
        if counts {
            let_go(at as usize);
        }
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { System.realloc(at, layout, size) };
        if !moved.is_null() {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::block(at, layout.size(), false);
                crate::copystat::block(moved, size, true);
            }
            if counts {
                let class = class_of(layout.size());
                let old = &COUNTS[set()].0;
                old[class].fetch_sub(layout.size() as u64, Relaxed);
                old[CLASSES + class].fetch_sub(1, Relaxed);
                made(moved, size);
            }
        }
        // (A block that could not grow stays where it was, alive, and is
        // no longer among the taken ones: its place holds a little less
        // than it should from here on.)
        moved
    }
}

#[global_allocator]
static HEAP: Heap = Heap;

/// Names of addresses, for the line.
struct Names {
    known: HashMap<usize, String>,
    symbols: Option<Symbols>,
    /// What each place had made when the last line was said.
    made_before: Vec<u64>,
}

/// The system's symbol library, asked for when the first line is said.
struct Symbols {
    from_address: unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32,
    process: *mut std::ffi::c_void,
}

// SAFETY: a function's address and the process's pseudo handle.
unsafe impl Send for Symbols {}

impl Symbols {
    fn load() -> Option<Symbols> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        type Initialize = unsafe extern "system" fn(*mut std::ffi::c_void, *const u16, i32) -> i32;
        type Options = unsafe extern "system" fn(u32) -> u32;
        // SAFETY: the system's own library and functions, by their names and
        // signatures.
        unsafe {
            let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let options: Options = std::mem::transmute(GetProcAddress(module, c"SymSetOptions".as_ptr().cast())?);
            let initialize: Initialize = std::mem::transmute(GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?);
            let from_address = std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32,
            >(GetProcAddress(module, c"SymFromAddr".as_ptr().cast())?);
            let process = GetCurrentProcess();
            // Undecorated names, loaded when asked for, no dialogs.
            options(0x2 | 0x4 | 0x200);
            // Our symbols lie beside the program. (It fails if a backtrace
            // was asked for before: then it is there already.)
            let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.to_path_buf())).unwrap_or_default();
            let beside: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(beside.as_os_str()).chain([0]).collect();
            initialize(process, beside.as_ptr(), 1);
            Some(Symbols { from_address, process })
        }
    }

    fn name(&self, address: usize) -> Option<String> {
        // `SYMBOL_INFO`: 88 bytes with the name's first character at 84.
        const NAME: usize = 84;
        const ROOM: usize = 512;
        let mut info = [0u64; (NAME + ROOM) / 8 + 1];
        let at = info.as_mut_ptr().cast::<u8>();
        let mut off = 0u64;
        // SAFETY: a buffer of the structure's size and the name's, its size
        // fields set as asked.
        unsafe {
            at.cast::<u32>().write(88);
            at.add(80).cast::<u32>().write(ROOM as u32);
            if (self.from_address)(self.process, address as u64 - 1, &mut off, at) == 0 {
                return None;
            }
            let name = std::ffi::CStr::from_ptr(at.add(NAME).cast());
            Some(name.to_string_lossy().into_owned())
        }
    }
}

impl Names {
    /// The module `address` lies in, and where in it.
    fn module(address: usize) -> (String, usize) {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
            GetModuleHandleExW,
        };
        let mut module = std::ptr::null_mut();
        let mut path = [0u16; 260];
        // SAFETY: an address, no name; plain queries.
        unsafe {
            let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
            if GetModuleHandleExW(flags, address as *const u16, &mut module) == 0 {
                return ("?".into(), address);
            }
            let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
            let path = String::from_utf16_lossy(&path[..len]);
            let file = path.rsplit('\\').next().unwrap_or("?").to_string();
            (file, address - module as usize)
        }
    }

    /// A name for `address`: its function's, or its module and place in it.
    fn of(&mut self, address: usize) -> String {
        if let Some(name) = self.known.get(&address) {
            return name.clone();
        }
        let name = match self.symbols.as_ref().and_then(|s| s.name(address)) {
            Some(name) => name,
            None => {
                let (file, at) = Self::module(address);
                format!("{}+{at:#x}", file.strip_suffix(".dll").or(file.strip_suffix(".exe")).unwrap_or(&file))
            }
        };
        self.known.insert(address, name.clone());
        name
    }

    /// A place by its stack: the innermost five functions that are not the
    /// allocator's or the standard library's, innermost first.
    fn place(&mut self, frames: &[usize]) -> String {
        let names: Vec<String> = frames.iter().filter(|&&f| f != 0).map(|&f| self.of(f)).collect();
        let text = place_text(&names);
        if text.is_empty() { "a stack not walked".to_owned() } else { text }
    }
}

/// Whether a function is the allocator's or the standard library's own (it
/// says nothing of whose a block is).
fn plumbing(name: &str) -> bool {
    const OF: [&str; 9] =
        ["heapsites", "alloc::", "core::", "std::", "hashbrown::", "__rust", "__rdl", "RawVec", "GlobalAlloc"];
    !name.contains("heapsites::tests")
        && OF.iter().any(|p| name.starts_with(p) || name.contains(&format!("<{p}")) || name.contains(&format!("::{p}")))
}

/// The innermost five of `names` that are not [`plumbing`], or, if all are,
/// the innermost three as they are.
fn place_text(names: &[String]) -> String {
    let own: Vec<&str> = names.iter().map(String::as_str).filter(|n| !plumbing(n)).take(5).collect();
    if own.is_empty() {
        names.iter().take(3).map(String::as_str).collect::<Vec<_>>().join(" < ")
    } else {
        own.join(" < ")
    }
}

/// A class's lower bound as text.
fn class_name(class: usize) -> String {
    let bytes = 16u64 << class;
    match bytes {
        b if b >= 1 << 30 => format!("{} GiB", b >> 30),
        b if b >= 1 << 20 => format!("{} MiB", b >> 20),
        b if b >= 1 << 10 => format!("{} KiB", b >> 10),
        b => format!("{b} B"),
    }
}

/// The line `our heap:`, with the switch on: what is alive by size, and
/// the places that hold and that made most. Called from the RAM line's
/// thread every ten seconds.
pub(crate) fn line() -> Option<String> {
    static NAMES: Mutex<Option<Names>> = Mutex::new(None);
    let [bytes, blocks] = alive()?;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let sizes: Vec<String> = (0..CLASSES)
        .filter_map(|class| {
            let (bytes, blocks, made) = (counted(0, class), counted(1, class), counted(2, class));
            // (A count below zero for a moment reads as nothing.)
            let (bytes, blocks) = (bytes as i64, blocks as i64);
            (blocks > 0 || made > 0).then(|| {
                format!("from {} {:.0} MB in {} ({} made)", class_name(class), mb(bytes.max(0) as u64), blocks.max(0), made)
            })
        })
        .collect();
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let names = names.get_or_insert_with(|| Names { known: HashMap::new(), symbols: Symbols::load(), made_before: vec![0; SITES] });
    // (place, bytes alive, blocks alive, bytes made since the last line)
    let mut places: Vec<(usize, i64, i64, u64)> = Vec::new();
    for (i, site) in PLACES.iter().enumerate() {
        if i != 0 && site.key.load(Relaxed) == 0 {
            continue;
        }
        let ever = site.ever.load(Relaxed);
        let since = ever.saturating_sub(std::mem::replace(&mut names.made_before[i], ever));
        places.push((i, site.bytes.load(Relaxed), site.blocks.load(Relaxed), since));
    }
    let known = places.len();
    let sampled: i64 = places.iter().map(|p| p.1.max(0)).sum();
    let text = |names: &mut Names, i: usize| {
        if i == 0 {
            return "places past the table's room".to_owned();
        }
        let frames: Vec<usize> = PLACES[i].frames.iter().map(|f| f.load(Relaxed)).collect();
        names.place(&frames)
    };
    places.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
    let holding: Vec<String> = places
        .iter()
        .take(12)
        .filter(|p| p.1 > 0)
        .map(|&(i, bytes, blocks, _)| format!("{:.0} MB in {blocks} taken: {}", mb(bytes as u64), text(names, i)))
        .collect();
    places.sort_unstable_by_key(|p| std::cmp::Reverse(p.3));
    let making: Vec<String> = places
        .iter()
        .take(6)
        .filter(|p| p.3 > 0)
        .map(|&(i, _, _, since)| format!("{:.0} MB: {}", mb(since), text(names, i)))
        .collect();
    Some(format!(
        "our heap (VICTORY_HEAP_SITES, a block taken every {} KiB a thread allocates): {:.0} MB alive in {blocks} blocks \
         | by size: {} | {known} places, {:.0} MB alive by the blocks taken ({} taken blocks left out, their line full) \
         | holding most: {} | made most since the last line: {}",
        STEP.load(Relaxed) >> 10,
        mb(bytes),
        sizes.join("; "),
        mb(sampled as u64),
        FULL.load(Relaxed),
        if holding.is_empty() { "nothing yet".to_owned() } else { holding.join(" || ") },
        if making.is_empty() { "nothing".to_owned() } else { making.join(" || ") },
    ))
}

/// The seconds between trims of the system's heaps (`VICTORY_HEAP_TRIM_S`,
/// 5 and more; unset or less: none).
fn trim_every() -> Option<u64> {
    static EVERY: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| trim_every_of(std::env::var("VICTORY_HEAP_TRIM_S").ok().as_deref()))
}

fn trim_every_of(value: Option<&str>) -> Option<u64> {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&s| s >= 5).map(|s| s.min(3600))
}

/// Asks the system to give back what the process's heaps keep free and
/// cached; whether it took the call.
fn trim() -> bool {
    use windows_sys::Win32::System::Memory::{HeapOptimizeResources, HeapSetInformation};
    /// `HEAP_OPTIMIZE_RESOURCES_INFORMATION`: the version (1) and flags.
    #[repr(C)]
    struct Asked(u32, u32);
    let asked = Asked(1, 0);
    // SAFETY: no heap named (all of the process's), the class's own
    // structure and its size.
    unsafe {
        HeapSetInformation(
            std::ptr::null_mut(),
            HeapOptimizeResources,
            (&raw const asked).cast(),
            size_of::<Asked>(),
        ) != 0
    }
}

/// Starts the trim's thread the first time, if the switch asks for one
/// (called with the frame-rate line's five-second part).
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let Some(every) = trim_every() else {
        return;
    };
    STARTED.call_once(|| {
        tracing::info!(every, "the system's heaps are asked to give back what they keep free (VICTORY_HEAP_TRIM_S)");
        let _ = std::thread::Builder::new().name("victory-heap-trim".into()).spawn(move || {
            let (mut said, mut given) = (0u32, 0i64);
            loop {
                std::thread::sleep(std::time::Duration::from_secs(every));
                let before = crate::rampool::process()[1] as i64;
                let started = std::time::Instant::now();
                let taken = trim();
                let after = crate::rampool::process()[1] as i64;
                given += before - after;
                // The first twenty, then one in ten.
                said += 1;
                if said <= 20 || said.is_multiple_of(10) {
                    tracing::info!(
                        "heap trim: (VICTORY_HEAP_TRIM_S) the private working set {} MB before, {} MB after, {} us; {} MB \
                         less over {said} trims so far; the system took the call: {taken}",
                        before >> 20,
                        after >> 20,
                        started.elapsed().as_micros(),
                        given >> 20,
                    );
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn the_switch_is_a_step_in_kib_or_off() {
        assert_eq!(step_of(&wide("1")), Some(256 << 10));
        assert_eq!(step_of(&wide("64")), Some(64 << 10));
        assert_eq!(step_of(&wide("1048576")), Some(1 << 30));
        assert_eq!(step_of(&wide("0")), None);
        assert_eq!(step_of(&wide("8")), None);
        assert_eq!(step_of(&wide("on")), None);
        assert_eq!(step_of(&wide("99999999999999999999999")), None);
        assert_eq!(trim_every_of(None), None);
        assert_eq!(trim_every_of(Some("2")), None);
        assert_eq!(trim_every_of(Some(" 30 ")), Some(30));
        assert_eq!(trim_every_of(Some("99999")), Some(3600));
    }

    #[test]
    fn a_block_counts_in_the_class_of_its_size() {
        assert_eq!(class_of(0), 0);
        assert_eq!(class_of(31), 0);
        assert_eq!(class_of(32), 1);
        assert_eq!(class_of(4096), 8);
        assert_eq!(class_of((1 << 20) - 1), 15);
        assert_eq!(class_of(1 << 20), 16);
        assert_eq!(class_of(1 << 30), CLASSES - 2);
        assert_eq!(class_of(usize::MAX), CLASSES - 1);
        assert_eq!(class_name(0), "16 B");
        assert_eq!(class_name(8), "4 KiB");
        assert_eq!(class_name(16), "1 MiB");
        assert_eq!(class_name(CLASSES - 1), "2 GiB");
    }

    /// One block a step, and every block as big as what is left.
    #[test]
    fn a_block_is_taken_once_a_step() {
        let step = 1000;
        let (mut left, mut taken) = (0, 0);
        for _ in 0..100 {
            let (t, now) = due(left, 100, step);
            left = now;
            taken += usize::from(t);
        }
        // The first, then every tenth after it (nine leave just its size).
        assert_eq!(taken, 10);
        assert_eq!(due(500, 5000, step), (true, step));
        assert_eq!(due(500, 499, step), (false, 1));
    }

    /// A block taken counts for its place until it is released; the same
    /// stack is the same place.
    #[test]
    fn a_taken_block_counts_for_its_place_while_it_lives() {
        let frames: [usize; DEPTH] = std::array::from_fn(|i| 0x7ff6_1234_0000 + i * 0x40);
        let place = place_of(&frames);
        assert_ne!(place, 0);
        assert_eq!(place_of(&frames), place);
        let mut other = frames;
        other[3] += 8;
        assert_ne!(place_of(&other), place);
        let site = &PLACES[place];
        let (a, b) = (0x00de_ad00_0000_1000usize, 0x00de_ad00_0000_2000usize);
        take(a, 256 << 10, &frames);
        take(b, 3 << 20, &frames);
        assert_eq!(site.bytes.load(Relaxed), (256 << 10) + (3 << 20));
        assert_eq!(site.blocks.load(Relaxed), 2);
        let_go(a);
        assert_eq!(site.bytes.load(Relaxed), 3 << 20);
        // Released twice, or never taken: nothing.
        let_go(a);
        let_go(0x00de_ad00_0000_3000);
        assert_eq!(site.blocks.load(Relaxed), 1);
        let_go(b);
        assert_eq!((site.bytes.load(Relaxed), site.blocks.load(Relaxed)), (0, 0));
        assert_eq!(site.ever.load(Relaxed), (256 << 10) + (3 << 20));
    }

    /// A line of the table holds eight blocks; a ninth there is left out
    /// and counted so.
    #[test]
    fn a_full_line_leaves_a_block_out() {
        let frames: [usize; DEPTH] = std::array::from_fn(|i| 0x7ff6_4321_0000 + i * 0x40);
        // Nine addresses of one line.
        let line = line_of(0x00be_ef00_0000_0000);
        let same: Vec<usize> =
            (0..).map(|i| 0x00be_ef00_0000_0000usize + i * 16).filter(|&at| line_of(at) == line).take(9).collect();
        let full = FULL.load(Relaxed);
        for &at in &same {
            take(at, 1 << 20, &frames);
        }
        let site = &PLACES[place_of(&frames)];
        assert_eq!(site.blocks.load(Relaxed), 8);
        assert!(FULL.load(Relaxed) > full);
        for &at in &same {
            let_go(at);
        }
        assert_eq!((site.bytes.load(Relaxed), site.blocks.load(Relaxed)), (0, 0));
    }

    #[test]
    fn a_place_is_named_by_its_own_functions() {
        let names: Vec<String> = [
            "alloc::raw_vec::RawVec<u8>::grow_one",
            "victory_gpu::heapsites::walked",
            "victory_gpu::shadow::pooled",
            "victory_gpu::shadow::Shadow::writing",
            "std::thread::local::LocalKey<T>::with",
            "victory_gpu::host::Host::execute",
        ]
        .map(str::to_owned)
        .to_vec();
        assert_eq!(
            place_text(&names),
            "victory_gpu::shadow::pooled < victory_gpu::shadow::Shadow::writing < victory_gpu::host::Host::execute"
        );
        assert_eq!(place_text(&names[..2]), "alloc::raw_vec::RawVec<u8>::grow_one < victory_gpu::heapsites::walked");
        assert!(plumbing("<alloc::vec::Vec<T> as core::clone::Clone>::clone"));
        assert!(!plumbing("victory_gpu::list::record"));
    }

    /// The walk finds this test's own frames, and they have names; the
    /// system takes the trim's call.
    #[test]
    fn a_stack_is_walked_and_named() {
        let mut frames = [0usize; DEPTH];
        // SAFETY: room for `DEPTH` frames.
        let n = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
                0,
                DEPTH as u32,
                frames.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            )
        };
        assert!(n >= 1);
        let mut names = Names { known: HashMap::new(), symbols: Symbols::load(), made_before: Vec::new() };
        assert!(!names.place(&frames).is_empty());
        assert!(trim());
        // Off unless asked: the tests' own blocks are not counted.
        if std::env::var_os("VICTORY_HEAP_SITES").is_none() {
            assert!(!on());
            assert!(line().is_none());
        }
    }

    /// With the switch (`VICTORY_HEAP_SITES=1 cargo test -p victory-gpu
    /// heapsites`; nothing without it): a big block of this test's shows in
    /// the counts and in the line while it lives, and its place is named.
    #[test]
    fn with_the_switch_a_big_block_is_counted_and_its_place_named() {
        if !on() {
            return;
        }
        let before = alive().unwrap()[0];
        let block = std::hint::black_box(vec![1u8; 96 << 20]);
        let now = alive().unwrap()[0];
        assert!(now.wrapping_sub(before) as i64 >= 90 << 20, "{before} then {now}");
        let said = line().unwrap();
        println!("{said}");
        assert!(said.contains("holding most: "));
        assert!(said.contains("with_the_switch_a_big_block"), "{said}");
        let held = PLACES.iter().map(|s| s.bytes.load(Relaxed)).max().unwrap();
        assert!(held >= 96 << 20);
        drop(block);
        let held = PLACES.iter().map(|s| s.bytes.load(Relaxed)).max().unwrap();
        assert!(held < 96 << 20, "the block's place let it go");
    }
}
