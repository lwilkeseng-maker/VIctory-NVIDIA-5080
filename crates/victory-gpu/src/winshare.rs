//! Windows of title memory that overlap, held once: one block of the PC's
//! memory a stretch of title addresses, and each window a buffer placed in
//! it at its own offset (`VICTORY_WINDOW_SHARE_MB`, off by default).
//!
//! A window of title memory outside buffers (`crate::shadow`, `made_window`)
//! that an ask without a length makes is its 4 MiB cell and 2 MiB past it
//! (a root view reads on from its address). The next cell's window begins
//! where those 2 MiB do, so neighbouring windows copy the same 2 MiB twice,
//! each in a buffer of its own. In the city (log of 2026-11-30 10:17,
//! diagnostics, RTX 5080): 5,246 MB of windows over 3,896 MB of title memory,
//! 695 windows (4,222 MB) in the PC's memory; the memory map's 591 private
//! allocations of 6.00 MB, all resident (3,540 MB), are those.
//!
//! Here the title's addresses are cut into stretches of `VICTORY_WINDOW_SHARE_MB`
//! MiB. A stretch gets one heap of the PC's memory (cached, as the windows'
//! own buffers are) as long as the stretch plus the 2 MiB a window reaches
//! past it; a window that begins in the stretch and ends inside the heap is
//! a buffer placed in it at its distance from the stretch's start. Two
//! windows over the same title bytes are then the same bytes of the PC's
//! memory. A window that does not fit (a long one) gets its own buffer as
//! before. A stretch's heap goes when the last window placed in it goes (the
//! buffer holds an object of ours that holds the heap).
//!
//! What it costs: no work a frame. A window made in a stretch that has a heap
//! is one placed buffer (no allocation, nothing to wait for); a stretch's
//! first window makes the heap (the PC's memory of the stretch, zeroed by the
//! system). A stretch with one window in it holds the whole stretch: with
//! windows far apart this takes more memory than it saves, so the stretch is
//! a setting (8 to 256 MiB). The city's overlap (1,350 MB) says that most
//! windows have a neighbour: that is what a stretch saves.
//!
//! What it assumes: a window's bytes may change under it by a refresh of
//! another window over the same title bytes. They change to the title's
//! bytes, which a refresh of its own would have copied too. Where shaders
//! write a window (declared ranges, copied back after the submission), a
//! refresh of the neighbour before that copy-back could put the title's
//! older bytes over what the shaders wrote; with `VICTORY_WC_NO_BACK` and
//! the card's own copies this title's windows had no CPU-searched shader
//! writes in the city run (the frame line for them stayed empty). Windows
//! with a side in the card's memory (whose CPU side is compared to tell
//! what to send) are not placed here: two of them over the same bytes would
//! each see the other's refresh as nothing new.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

const MIB: u64 = 1 << 20;
const K64: u64 = 64 << 10;

/// The stretch in bytes, 0 when off: `VICTORY_WINDOW_SHARE_MB` (a power of
/// two from 8 to 256; anything else, off). In builds with in-run A/B, the
/// name `VICTORY_WINDOW_SHARE` switches it (32 MiB when no size is set).
pub(crate) fn stretch() -> u64 {
    let set = self::set();
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_WINDOW_SHARE") {
        return if on { if set > 0 { set } else { 32 * MIB } } else { 0 };
    }
    set
}

/// The stretch as set (`VICTORY_WINDOW_SHARE_MB`), whatever an A/B phase
/// says now: 0 when the switch is not set.
pub(crate) fn set() -> u64 {
    static SET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SET.get_or_init(|| {
        let mb = std::env::var("VICTORY_WINDOW_SHARE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let bytes = stretch_of(mb);
        if bytes > 0 {
            tracing::info!(mb = bytes >> 20, "windows of title memory that overlap are held once, in heaps a stretch of title addresses (VICTORY_WINDOW_SHARE_MB)");
        }
        bytes
    })
}

/// Ranges shaders were declared to write in windows in the PC's memory
/// alone that begin in a stretch with a heap alive, and their bytes: what
/// the module's doc assumes does not happen (a neighbour's refresh between
/// such a range's snapshot and its copy-back is taken for a shader's write,
/// or lies over one). The RAM line shows it; while it stays 0 in a game the
/// switch's risk was not met there.
static WRITTEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Shaders are declared to write `len` bytes of the window in the PC's
/// memory alone that begins at `start` (asked with the switch set only, once
/// per range and submission): counted if its stretch has a heap alive, and
/// said in the log the first time.
pub(crate) fn written(start: u64, len: u64) {
    let stretch = self::set();
    if stretch == 0 {
        return;
    }
    let base = start / stretch * stretch;
    let alive = STRETCHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|map| map.get(&base).is_some_and(|w| w.strong_count() > 0));
    if !alive {
        return;
    }
    WRITTEN[1].fetch_add(len, Ordering::Relaxed);
    if WRITTEN[0].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{start:#x}"),
            len,
            "shaders write a window of title memory in a stretch windows share (VICTORY_WINDOW_SHARE_MB): a neighbouring \
             window's refresh may be taken for their writes; counted on the RAM line from here on"
        );
    }
}

/// For the RAM line: [`WRITTEN`].
pub(crate) fn written_so_far() -> [u64; 2] {
    [WRITTEN[0].load(Ordering::Relaxed), WRITTEN[1].load(Ordering::Relaxed)]
}

/// The stretch in bytes for a setting in MiB (0: off).
fn stretch_of(mb: Option<u64>) -> u64 {
    match mb {
        Some(mb) if mb.is_power_of_two() && (8..=256).contains(&mb) => mb * MIB,
        _ => 0,
    }
}

/// Where a window `[start, start + len)` lies in its stretch's heap, if it
/// fits: the stretch's start and the window's offset in it. `reach` is how
/// far past its stretch a window may end.
fn place(start: u64, len: u64, stretch: u64, reach: u64) -> Option<(u64, u64)> {
    if stretch == 0 || len == 0 || !start.is_multiple_of(K64) {
        return None;
    }
    let base = start / stretch * stretch;
    let offset = start - base;
    (offset + len <= stretch + reach).then_some((base, offset))
}

/// The heap of one stretch of title addresses.
struct Stretch {
    heap: ID3D12Heap,
    bytes: u64,
}

impl Drop for Stretch {
    fn drop(&mut self) {
        HEAPS[0].fetch_sub(1, Ordering::Relaxed);
        HEAPS[1].fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Stretch {}
// SAFETY: as above.
unsafe impl Sync for Stretch {}

/// The heaps alive, by their stretch's start. A heap stays while a window
/// placed in it does (the windows hold it, [`hold`]); an entry whose heap
/// went is made again by the next window there.
static STRETCHES: Mutex<Option<HashMap<u64, Weak<Stretch>>>> = Mutex::new(None);

/// Heaps alive and their bytes; windows placed in them alive and their bytes;
/// windows that did not fit (made as before) since the start.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISSED: AtomicU64 = AtomicU64::new(0);

/// For the RAM line: heaps alive and their bytes, windows placed in them and
/// their bytes, windows that did not fit since the start.
pub(crate) fn counts() -> [u64; 5] {
    [
        HEAPS[0].load(Ordering::Relaxed),
        HEAPS[1].load(Ordering::Relaxed),
        PLACED[0].load(Ordering::Relaxed),
        PLACED[1].load(Ordering::Relaxed),
        MISSED.load(Ordering::Relaxed),
    ]
}

/// A buffer for the window `[start, start + len)` placed in its stretch's
/// heap (made if there is none), mapped; `None`: off, the window does not
/// fit, or the host refused (the caller makes the window as before).
/// `reach` is how far a window may end past its stretch.
pub(crate) fn window(start: u64, len: u64, reach: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let stretch = self::stretch();
    if stretch == 0 {
        return None;
    }
    let Some((base, offset)) = place(start, len, stretch, reach.max(K64)) else {
        MISSED.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let host = crate::host::host()?;
    let device = &host.device;
    let held = {
        let mut map = STRETCHES.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&base).and_then(Weak::upgrade) {
            Some(held) => held,
            None => {
                let bytes = stretch + reach.max(K64).next_multiple_of(K64);
                let held = Arc::new(made(device, bytes)?);
                // Entries whose heap went are dropped on the way.
                map.retain(|_, w| w.strong_count() > 0);
                map.insert(base, Arc::downgrade(&held));
                held
            }
        }
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: inside the heap (`place`), which the buffer holds from here on
    // ([`hold`]); buffers may overlap in a heap.
    let placed = unsafe { device.CreatePlacedResource(&held.heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) };
    let made = placed.ok().and(made)?;
    let mut data = std::ptr::null_mut();
    // SAFETY: the whole of a buffer in the PC's memory.
    if unsafe { made.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
        return None;
    }
    hold(&made, held, len);
    #[cfg(feature = "diagnostics")]
    crate::book::made(&made, || "a window in a shared stretch".into());
    Some((made, data.cast()))
}

/// A heap of `bytes` of the PC's memory, cached, for buffers, resident and
/// mapped.
fn made(device: &ID3D12Device, bytes: u64) -> Option<Stretch> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, bytes, "no heap for a stretch of windows");
        return None;
    }
    let heap = heap?;
    if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, "a heap for a stretch of windows is not resident");
        return None;
    }
    crate::host::name(&heap, || format!("windows of title memory, a stretch of {} MiB", bytes >> 20));
    HEAPS[0].fetch_add(1, Ordering::Relaxed);
    HEAPS[1].fetch_add(bytes, Ordering::Relaxed);
    Some(Stretch { heap, bytes })
}

/// The private data a placed window holds ([`Hold`]).
const KEY: GUID = GUID::from_u128(0x3c5e_9a41_7d2b_4f86_b1e0_59c4_a8d2_6e17);

/// What a window placed in a stretch holds: the stretch's heap, and its own
/// bytes for the counts. Freed when the buffer goes.
#[repr(C)]
struct Hold {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    stretch: Arc<Stretch>,
    len: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static HOLD: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Hold>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Hold>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Hold>());
            PLACED[0].fetch_sub(1, Ordering::Relaxed);
            PLACED[1].fetch_sub(gone.len, Ordering::Relaxed);
            drop(gone);
        }
        left
    }
}

/// Makes `buffer` hold `stretch` until its last reference goes.
fn hold(buffer: &ID3D12Resource, stretch: Arc<Stretch>, len: u64) {
    PLACED[0].fetch_add(1, Ordering::Relaxed);
    PLACED[1].fetch_add(len, Ordering::Relaxed);
    let made = Box::into_raw(Box::new(Hold { methods: &HOLD.0, references: AtomicU32::new(1), stretch, len }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if buffer.SetPrivateDataInterface(&KEY, &object).is_err() {
            // The heap is never let go rather than gone under a buffer.
            std::mem::forget(object);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_is_a_power_of_two_from_8_to_256_mib() {
        assert_eq!(stretch_of(None), 0);
        assert_eq!(stretch_of(Some(0)), 0);
        assert_eq!(stretch_of(Some(4)), 0);
        assert_eq!(stretch_of(Some(24)), 0);
        assert_eq!(stretch_of(Some(512)), 0);
        assert_eq!(stretch_of(Some(8)), 8 * MIB);
        assert_eq!(stretch_of(Some(32)), 32 * MIB);
        assert_eq!(stretch_of(Some(256)), 256 * MIB);
    }

    /// Windows of a 4 MiB cell and 2 MiB past it lie in the heap of the
    /// stretch they begin in, the last cell's reaching into the reach; a
    /// longer window, or one not on a 64 KiB line, is left out.
    #[test]
    fn windows_that_begin_in_a_stretch_and_end_in_its_heap_are_placed() {
        let (s, r) = (32 * MIB, 2 * MIB);
        assert_eq!(place(0x1_0000_0000, 6 * MIB, s, r), Some((0x1_0000_0000, 0)));
        assert_eq!(place(0x1_0000_0000 + 4 * MIB, 6 * MIB, s, r), Some((0x1_0000_0000, 4 * MIB)));
        assert_eq!(place(0x1_0000_0000 + 28 * MIB, 6 * MIB, s, r), Some((0x1_0000_0000, 28 * MIB)));
        assert_eq!(place(0x1_0000_0000 + 32 * MIB, 6 * MIB, s, r), Some((0x1_0000_0000 + 32 * MIB, 0)));
        assert_eq!(place(0x1_0000_0000 + 28 * MIB, 8 * MIB, s, r), None);
        assert_eq!(place(0x1_0000_0000 + 0x1000, 6 * MIB, s, r), None);
        assert_eq!(place(0x1_0000_0000, 6 * MIB, 0, r), None);
        // A tail from a 256 KiB step to the cell's end and the reach.
        assert_eq!(place(0x1_0000_0000 + 0x4_0000, 6 * MIB - 0x4_0000, s, r), Some((0x1_0000_0000, 0x4_0000)));
    }

    /// A range shaders write is counted only where a stretch's heap is alive
    /// (none is here), and only with the switch set.
    #[test]
    fn shader_writes_outside_live_stretches_are_not_counted() {
        let before = written_so_far();
        written(0x7_0000_0000, 4096);
        assert_eq!(written_so_far(), before);
    }

    /// Two windows placed over the same title bytes are the same bytes; the
    /// heap goes with the last of them.
    #[test]
    fn overlapping_windows_share_their_bytes_and_their_heap() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(made) = made(&host.device, 8 * MIB + 2 * MIB) else {
            return;
        };
        let held = Arc::new(made);
        let heaps = HEAPS[0].load(Ordering::Relaxed);
        let place_at = |offset: u64, len: u64| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: len,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut b: Option<ID3D12Resource> = None;
            // SAFETY: inside the heap.
            unsafe { host.device.CreatePlacedResource(&held.heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut b) }.ok()?;
            let b = b?;
            let mut data = std::ptr::null_mut();
            // SAFETY: a buffer in the PC's memory.
            unsafe { b.Map(0, None, Some(&mut data)) }.ok()?;
            hold(&b, held.clone(), len);
            Some((b, data.cast::<u8>()))
        };
        let Some((a, pa)) = place_at(0, 6 * MIB) else { return };
        let Some((b, pb)) = place_at(4 * MIB, 6 * MIB) else { return };
        // SAFETY: inside both mappings: 4 MiB into the first is the second's start.
        unsafe {
            pa.add(4 * MIB as usize + 17).write(0x5a);
            assert_eq!(pb.add(17).read(), 0x5a);
        }
        drop(held);
        drop(a);
        // The second still holds the heap.
        // SAFETY: as above.
        unsafe { assert_eq!(pb.add(17).read(), 0x5a) };
        drop(b);
        assert_eq!(HEAPS[0].load(Ordering::Relaxed), heaps - 1);
    }
}
