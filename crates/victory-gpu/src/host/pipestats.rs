//! What the card's pipeline did for the title's lists, by its own counters
//! (`VICTORY_PIPE_STATS=1`; off by default, in every build).
//!
//! Runs 95-96 and 108-109 put the card's ~48 ms a frame in the title's own
//! work: ~9,400 commands, ~6,125 of them indirect mesh-shader draws at 3-6 us
//! each, and fewer pixels (DLSS Performance) did not shorten the frame. Two
//! questions are left that timestamps cannot answer. Our translated mesh
//! shaders declare the most vertices and primitives a group may write and
//! cull the slots they leave unused: how many primitives then reach the
//! clipper (`CInvocations`) against how many come out of it (`CPrimitives`)?
//! And how many pixel shader runs a frame are there against the 2560x1440
//! screen (overdraw)?
//!
//! Each host list gets one pipeline-statistics query for its whole recording:
//! begun where it is made or reset (where `crate::cardmeter` begins its
//! timestamp), ended and resolved by the list itself where it closes. The
//! query is the mesh-aware kind (`PIPELINE_STATISTICS1`: `MSInvocations`,
//! `MSPrimitives`, `ASInvocations`) when the device says it counts them,
//! else the plain one. A list keeps one place in the read-back buffer for
//! its whole life ([`Slot`]). When the title's lists go to the queue, the
//! fence value their submission signals is noted with their places; once a
//! frame the places whose value the host fence has reached are read and
//! added up ([`collect`]). Nothing waits for the card. Every 5 s a line
//! gives the per-frame averages ([`line`]).
//!
//! What it may disturb: a pipeline-statistics query that is open across a
//! list can make the driver drain the pipeline where it begins and ends; one
//! pair a list (some 200 lists a frame) is the cost. The lists of our own
//! (copies, compares) are not counted; their queries are ended and never
//! read. If a list is reset, recorded and run again before an earlier run's
//! place was read, the later run's counts are read for both (the same
//! commands, as a rule).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Host, HostList, host};

/// Places in the read-back buffer: one per live host list (some 1,500).
const SLOTS: u32 = 4096;
/// Submissions noted and not read yet, at most.
const PENDING_MOST: usize = 1 << 16;
/// The screen the overdraw figure is of.
const SCREEN: f64 = 2560.0 * 1440.0;

const _: () = assert!(size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>() == 112);
const _: () = assert!(size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>() == 88);

/// Whether the title's lists are counted.
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_PIPE_STATS")
}

struct Made {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The read-back buffer's bytes, mapped for good.
    mapped: usize,
    /// `PIPELINE_STATISTICS1` (with the mesh counts), else the plain kind.
    mesh: bool,
}

// SAFETY: free-threaded host objects and a mapping only read.
unsafe impl Send for Made {}
// SAFETY: as above.
unsafe impl Sync for Made {}

impl Made {
    fn kind(&self) -> D3D12_QUERY_TYPE {
        if self.mesh { D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 } else { D3D12_QUERY_TYPE_PIPELINE_STATISTICS }
    }
    fn stride(&self) -> u64 {
        if self.mesh { 112 } else { 88 }
    }
}

static MADE: OnceLock<Option<Made>> = OnceLock::new();

/// Made at the first list's [`Slot`], by the host making that list (it may
/// not be the global one yet).
fn made() -> Option<&'static Made> {
    MADE.get().and_then(Option::as_ref)
}

fn make(host: &Host) -> Option<Made> {
    let device = &host.device;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
    // SAFETY: a plain query into a struct of the size given.
    let mesh_counted = unsafe {
        device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, (&raw mut options).cast(), size_of_val(&options) as u32)
            .is_ok()
    } && options.MeshShaderPipelineStatsSupported.as_bool();
    let heap_of = |kind: D3D12_QUERY_HEAP_TYPE| -> Option<ID3D12QueryHeap> {
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        unsafe { device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: kind, Count: SLOTS, NodeMask: 0 }, &mut heap) }
            .ok()?;
        heap
    };
    let (heap, mesh) = match mesh_counted.then(|| heap_of(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1)).flatten() {
        Some(heap) => (heap, true),
        None => (heap_of(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS)?, false),
    };
    let stride = if mesh { 112 } else { 88 };
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(SLOTS) * stride,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut back: Option<ID3D12Resource> = None;
    // SAFETY: plain object creation; the buffer is mapped once and stays so.
    let (back, mapped) = unsafe {
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        let back = back?;
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        (back, mapped)
    };
    if mapped.is_null() {
        return None;
    }
    tracing::info!(
        mesh_counts = mesh,
        "the title's lists are counted by the card's pipeline statistics (VICTORY_PIPE_STATS=1), a line every 5 s"
    );
    Some(Made { heap, back, mapped: mapped as usize, mesh })
}

/// Places given back by lists that are gone.
static FREE: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// Places never given yet.
static NEXT: AtomicU32 = AtomicU32::new(0);

/// A host list's place in the read-back buffer, for its whole life; none
/// when the switch is off, nothing could be made, or every place is taken.
pub(crate) struct Slot(u32);

impl Slot {
    pub(crate) fn take(host: &Host) -> Slot {
        if !on() || MADE.get_or_init(|| make(host)).is_none() {
            return Slot(u32::MAX);
        }
        if let Some(at) = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Slot(at);
        }
        let at = NEXT.fetch_add(1, Relaxed);
        Slot(if at < SLOTS { at } else { u32::MAX })
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        if self.0 != u32::MAX {
            FREE.lock().unwrap_or_else(|e| e.into_inner()).push(self.0);
        }
    }
}

/// The list is open and empty: its query begins, unless it is open already
/// (a list left open across a reset, `HostList::leave_open`).
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, slot: &Slot, open: &AtomicBool) {
    if slot.0 == u32::MAX {
        return;
    }
    let Some(m) = made() else { return };
    if open.swap(true, Relaxed) {
        return;
    }
    // SAFETY: an open list and our heap; the query is not active.
    unsafe { list.BeginQuery(&m.heap, m.kind(), slot.0) };
}

/// The list closes: its query ends and the counts go to its place when the
/// card gets here.
pub(crate) fn end(list: &ID3D12GraphicsCommandList, slot: &Slot, open: &AtomicBool) {
    if !open.swap(false, Relaxed) {
        return;
    }
    let Some(m) = made() else { return };
    // SAFETY: an open list, our heap with this query active, and the place's
    // own bytes of our read-back buffer.
    unsafe {
        list.EndQuery(&m.heap, m.kind(), slot.0);
        list.ResolveQueryData(&m.heap, m.kind(), slot.0, 1, &m.back, u64::from(slot.0) * m.stride());
    }
}

/// The list is closed for a reset, its commands thrown away: the query is
/// ended (a list may not close with one active) and not resolved.
pub(crate) fn abandon(list: &ID3D12GraphicsCommandList, slot: &Slot, open: &AtomicBool) {
    if !open.swap(false, Relaxed) {
        return;
    }
    let Some(m) = made() else { return };
    // SAFETY: an open list and our heap with this query active.
    unsafe { list.EndQuery(&m.heap, m.kind(), slot.0) };
}

/// Submissions sent: the fence value each signals and the places of its
/// title lists.
static PENDING: Mutex<VecDeque<(u64, u32)>> = Mutex::new(VecDeque::new());

/// The lists `runs` went to the queue (or were handed to the thread that
/// sends them) in a submission that signals `fence` on the host fence. Only
/// the title's are noted: a list of ours that goes the same way (the
/// present's copy, an internal upload) has had no title call recorded into
/// it in its life.
pub(crate) fn sent(runs: &[&HostList], fence: u64) {
    if !on() {
        return;
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for list in runs {
        let at = list.pipe.0;
        if at != u32::MAX && list.title_calls() > 0 && pending.len() < PENDING_MOST {
            pending.push_back((fence, at));
        }
    }
}

/// What is counted, in the order of `D3D12_QUERY_DATA_PIPELINE_STATISTICS1`
/// (the plain kind is its first eleven).
const COUNTS: usize = 14;
const IA_VERTICES: usize = 0;
const IA_PRIMITIVES: usize = 1;
const VS_INVOCATIONS: usize = 2;
const C_INVOCATIONS: usize = 5;
const C_PRIMITIVES: usize = 6;
const PS_INVOCATIONS: usize = 7;
const CS_INVOCATIONS: usize = 10;
const AS_INVOCATIONS: usize = 11;
const MS_INVOCATIONS: usize = 12;
const MS_PRIMITIVES: usize = 13;

/// Since the last line: the counts, then the lists read.
static TOTALS: [AtomicU64; COUNTS + 1] = [const { AtomicU64::new(0) }; COUNTS + 1];

/// The places of submissions the card has finished are read and added up.
/// Called once a frame; never waits.
pub(crate) fn collect() {
    if !on() {
        return;
    }
    let (Some(host), Some(m)) = (host(), made()) else {
        return;
    };
    // SAFETY: a plain query.
    let completed = unsafe { host.fence.GetCompletedValue() };
    // (A removed device answers u64::MAX: nothing it says is read.)
    if completed == u64::MAX {
        return;
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let words = (m.stride() / 8) as usize;
    while let Some(&(fence, at)) = pending.front() {
        if fence > completed {
            break;
        }
        pending.pop_front();
        let mut counts = [0u64; COUNTS];
        // SAFETY: the place's bytes of the mapped read-back buffer, which
        // the card resolved into before the fence value was reached.
        unsafe {
            let p = (m.mapped as *const u64).add(at as usize * words);
            for (i, c) in counts.iter_mut().take(words).enumerate() {
                *c = p.add(i).read_volatile();
            }
        }
        for (total, count) in TOTALS.iter().zip(counts) {
            total.fetch_add(count, Relaxed);
        }
        TOTALS[COUNTS].fetch_add(1, Relaxed);
    }
}

/// Frames and when the 5 s began.
static WINDOW: Mutex<Option<(std::time::Instant, f64)>> = Mutex::new(None);

/// From the frame-rate line, with the frames since its last: every 5 s a
/// line of the per-frame averages.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(frames) = five_seconds(&WINDOW, frames) else {
        return;
    };
    let Some(m) = made() else {
        return;
    };
    let totals: [u64; COUNTS + 1] = std::array::from_fn(|i| TOTALS[i].swap(0, Relaxed));
    tracing::info!("{}", format_line(&totals, frames, m.mesh));
}

/// The line for `totals` (the counts, then the lists read) over `frames`.
fn format_line(totals: &[u64; COUNTS + 1], frames: f64, mesh: bool) -> String {
    let per = |i: usize| totals[i] as f64 / frames;
    let share = |a: usize, b: usize| if totals[b] == 0 { 0.0 } else { 100.0 * totals[a] as f64 / totals[b] as f64 };
    let mesh_counts = if mesh {
        format!(
            "MSInvocations {:.0} MSPrimitives {:.0} ASInvocations {:.0}",
            per(MS_INVOCATIONS),
            per(MS_PRIMITIVES),
            per(AS_INVOCATIONS)
        )
    } else {
        "MSInvocations - MSPrimitives - ASInvocations - (no mesh counts: PIPELINE_STATISTICS)".to_string()
    };
    format!(
        "pipeline statistics per frame over {frames:.0} frames ({:.0} title lists read a frame): IAVertices {:.0} IAPrimitives {:.0} \
         VSInvocations {:.0} CInvocations {:.0} CPrimitives {:.0} ({:.1} % of CInvocations) PSInvocations {:.0} ({:.2} per 2560x1440 pixel) \
         CSInvocations {:.0} {mesh_counts}",
        per(COUNTS),
        per(IA_VERTICES),
        per(IA_PRIMITIVES),
        per(VS_INVOCATIONS),
        per(C_INVOCATIONS),
        per(C_PRIMITIVES),
        share(C_PRIMITIVES, C_INVOCATIONS),
        per(PS_INVOCATIONS),
        per(PS_INVOCATIONS) / SCREEN,
        per(CS_INVOCATIONS),
    )
}

/// Adds `frames` to the window; once it is 5 s old, its frames, and a new
/// window begins.
pub(crate) fn five_seconds(window: &Mutex<Option<(std::time::Instant, f64)>>, frames: f64) -> Option<f64> {
    let mut w = window.lock().unwrap_or_else(|e| e.into_inner());
    let (since, sum) = w.get_or_insert_with(|| (std::time::Instant::now(), 0.0));
    *sum += frames;
    if since.elapsed() < std::time::Duration::from_secs(5) {
        return None;
    }
    let all = *sum;
    *w = Some((std::time::Instant::now(), 0.0));
    (all > 0.0).then_some(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_gives_per_frame_counts_and_shares() {
        let mut totals = [0u64; COUNTS + 1];
        totals[C_INVOCATIONS] = 4_000;
        totals[C_PRIMITIVES] = 1_000;
        totals[PS_INVOCATIONS] = (SCREEN as u64) * 6;
        totals[MS_PRIMITIVES] = 8_000;
        totals[COUNTS] = 400;
        let text = format_line(&totals, 2.0, true);
        assert!(text.contains("over 2 frames (200 title lists read a frame)"), "{text}");
        assert!(text.contains("CInvocations 2000 CPrimitives 500 (25.0 % of CInvocations)"), "{text}");
        assert!(text.contains("(3.00 per 2560x1440 pixel)"), "{text}");
        assert!(text.contains("MSPrimitives 4000"), "{text}");
        let plain = format_line(&totals, 2.0, false);
        assert!(plain.contains("no mesh counts"), "{plain}");
        // Nothing clipped: no share, not a division by zero.
        assert!(format_line(&[0; COUNTS + 1], 1.0, true).contains("(0.0 % of CInvocations)"));
    }

    #[test]
    fn a_window_gives_its_frames_only_when_five_seconds_old() {
        let window = Mutex::new(None);
        assert_eq!(five_seconds(&window, 10.0), None);
        assert_eq!(five_seconds(&window, 10.0), None);
        // Make it old.
        *window.lock().unwrap() = Some((std::time::Instant::now() - std::time::Duration::from_secs(6), 20.0));
        assert_eq!(five_seconds(&window, 5.0), Some(25.0));
        assert_eq!(five_seconds(&window, 1.0), None);
    }

    /// On the card (none: returns): the heap and read-back buffer are made,
    /// a list's query begins and ends (once each, however often asked),
    /// resolves into its place, and the device is not removed.
    #[test]
    fn a_lists_query_runs_and_resolves_on_the_card() {
        let Some(host) = host() else {
            return;
        };
        let Some(m) = MADE.get_or_init(|| make(host)).as_ref() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        // A place of its own, not one a list of the switch would take.
        let slot = Slot(SLOTS - 1);
        let open = AtomicBool::new(false);
        // (The list began open: the switch is off in tests, so it holds no query yet.)
        begin(&list.list, &slot, &open);
        begin(&list.list, &slot, &open);
        assert!(open.load(Relaxed));
        end(&list.list, &slot, &open);
        assert!(!open.load(Relaxed));
        end(&list.list, &slot, &open);
        list.close();
        host.execute(&[&list]);
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        // SAFETY: the place's bytes, resolved by a list that has run.
        let ia_vertices = unsafe { (m.mapped as *const u64).add((SLOTS - 1) as usize * (m.stride() / 8) as usize).read_volatile() };
        assert_eq!(ia_vertices, 0, "nothing was drawn");
        std::mem::forget(slot);
    }

    #[test]
    fn the_counts_sit_where_the_query_data_has_them() {
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, CInvocations), C_INVOCATIONS * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, CPrimitives), C_PRIMITIVES * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, PSInvocations), PS_INVOCATIONS * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, CSInvocations), CS_INVOCATIONS * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, ASInvocations), AS_INVOCATIONS * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, MSInvocations), MS_INVOCATIONS * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS1, MSPrimitives), MS_PRIMITIVES * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS, CSInvocations), CS_INVOCATIONS * 8);
        assert_eq!(std::mem::offset_of!(D3D12_QUERY_DATA_PIPELINE_STATISTICS, VSInvocations), VS_INVOCATIONS * 8);
    }
}
