//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(crate) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// `VICTORY_SEND_OWN_COPIED=1` (off by default; `VICTORY_AB` can flip it
/// while the title runs): only copies with bytes that the title's buffer
/// copies wrote lately (done by us when a submission is prepared: the reason
/// for [`own`], see the file) send their long runs out of memory of the
/// submission's own; the others send them straight out of their CPU sides'
/// staging buffers, as with `VICTORY_SEND_OWN=0`. Short runs (pairs) go as
/// before. What the title's CPU writes it does not write while the card
/// still reads it, as on the console.
///
/// Ported from remijn/VIctory-NVIDIA 683e0816 (upstream pull request 3726,
/// GPL-3.0),
/// fitted to this tree's laying out ([`lay_out_with`]): on an RTX 3080
/// (Series S, 60 s from one save) 21.1 -> 21.8 fps, preparing a frame 35.1 ->
/// 32.9 ms; taking every send into own memory cost ~3 ms a frame there, and
/// `VICTORY_SEND_OWN=0` took 4 ms off preparing. Here the sends are 46-55 MB
/// a frame in the city, nearly all long runs. Besides the title's buffer
/// copies (`HostList::defer_copy`), its `CopyMemoryToMemoryX` and the copies
/// placed in its lists are noted too ([`note_copied`]).
pub(crate) fn own_copied() -> bool {
    if !own() {
        return false;
    }
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_SEND_OWN_COPIED") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN_COPIED").is_some_and(|v| v == "1"))
}

/// The 64 KiB blocks of title memory the title's buffer copies wrote, and
/// the frame they last did ([`own_copied`]).
static COPIED: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);

/// Frames a block a copy wrote keeps its sends in own memory: past every
/// submission that may still be in the air (the relay's two frames).
const COPIED_FRAMES: u64 = 8;

/// The title's buffer copy writes `[at, at + len)` ([`own_copied`]). Noted
/// whenever the switch is on, so that `VICTORY_AB` turning it on finds the
/// blocks of the last frames.
pub(crate) fn note_copied(at: usize, len: usize) {
    if len == 0 || !copies_noted() {
        return;
    }
    let frame = crate::frame::current();
    let mut all = COPIED.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(Default::default);
    for block in at >> 16..=(at + len - 1) >> 16 {
        all.insert(block, frame);
    }
    // (Now and then: what no copy wrote for a while goes.)
    if all.len() > 4096 {
        all.retain(|_, f| frame.saturating_sub(*f) <= COPIED_FRAMES);
    }
}

/// Whether [`note_copied`] keeps its notes: the switch asked for, or named
/// by `VICTORY_AB` (which may turn it on later in the run).
fn copies_noted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(any(feature = "diagnostics", feature = "ab"))]
        if crate::ab::bit("VICTORY_SEND_OWN_COPIED").is_some() {
            return true;
        }
        std::env::var_os("VICTORY_SEND_OWN_COPIED").is_some_and(|v| v == "1")
    })
}

/// Whether a title buffer copy wrote any of `[at, at + len)` lately.
fn copied_lately(all: &std::collections::HashMap<usize, u64>, frame: u64, at: usize, len: usize) -> bool {
    len != 0
        && (at >> 16..=(at + len - 1) >> 16).any(|block| all.get(&block).is_some_and(|f| frame.saturating_sub(*f) <= COPIED_FRAMES))
}

/// For each of `dirty`, whether its long runs go straight out of its CPU
/// side's staging buffer ([`own_copied`]): it has one, and none of its
/// ranges lies in a block a title buffer copy wrote lately. All `false`
/// with the switch off.
fn direct_of(dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)]) -> Vec<Option<ID3D12Resource>> {
    if !own_copied() {
        return vec![None; dirty.len()];
    }
    let frame = crate::frame::current();
    let all = COPIED.lock().unwrap_or_else(|e| e.into_inner());
    let empty = std::collections::HashMap::new();
    let all = all.as_ref().unwrap_or(&empty);
    dirty
        .iter()
        .map(|(shadow, ranges)| {
            let staging = shadow.card_sides().and_then(|(staging, _, _)| staging.cloned())?;
            let start = shadow.span().0 as usize;
            (!ranges.iter().any(|&(a, b)| copied_lately(all, frame, start + a, b - a))).then_some(staging)
        })
        .collect()
}

/// Since the last frame-rate line: bytes sent straight out of CPU sides by
/// [`own_copied`].
pub(super) static DIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// Whether the submitting thread leaves the pass to a thread of its own
/// (`VICTORY_SEND_PASS_AWAY=1`, or `VICTORY_SEND_PASS_ASIDE=1`, which asks
/// for the same; off by default): until it is made, the changed words go up
/// as copies, as with `VICTORY_SEND_OWN=0`.
///
/// Made by the submitting thread at its first use, the create can wait in
/// the driver for its shader cache while pipeline workers compile, longer
/// than 30 s in a run with an empty cache. The title's present waits on
/// the submitting thread (`Lane::wait_presents`), so its watchdog ends the
/// run.
fn away() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        ["VICTORY_SEND_PASS_AWAY", "VICTORY_SEND_PASS_ASIDE"].iter().any(|name| std::env::var_os(name).is_some_and(|v| v == "1"))
    })
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    if !away() {
        return PASS.get_or_init(|| make_pass(&host.device)).as_ref();
    }
    if let Some(made) = PASS.get() {
        return made.as_ref();
    }
    static ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ASKED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        let device = host.device.clone();
        let began = std::time::Instant::now();
        let spawned = std::thread::Builder::new()
            .name("victory-send-pass".into())
            .spawn(move || {
                PASS.get_or_init(|| make_pass(&device));
                tracing::info!(
                    ms = began.elapsed().as_millis() as u64,
                    "the pass for changed words is made (VICTORY_SEND_PASS_AWAY)"
                );
            });
        if spawned.is_err() {
            return PASS.get_or_init(|| make_pass(&host.device)).as_ref();
        }
    }
    None
}

fn make_pass(device: &ID3D12Device) -> Option<Pass> {
    let code = compile(
        SCATTER,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .ok()?;
    // SAFETY: the code lives through the calls; the root signature is
    // inside it.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).ok()?;
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .ok()?;
        name(&pso, || "victory: changed words sent to the card".into());
        Some(Pass { root, pso })
    }
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// The fewest bytes [`SPARE`] held since the last [`trim`] (written under its
/// lock): that much lay there through the whole interval and no taking
/// wanted it.
static SPARE_LOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a trim under memory pressure lets go only of the spares that no
/// taking wanted since the trim before (`VICTORY_SEND_SPARE_HOT=1`; off by
/// default: all but 16 MiB go, as before).
///
/// Outdoors on a 64 GB PC with ~6 GB free the pressure does not clear, the
/// sweep trims every 1.5 s, and each time the spares went the next takings
/// made theirs again, on the submitting thread: 0.2 to 0.5 buffers of 8 MiB
/// or more a frame at 20 to 57 ms each, 5 to 16 ms of every frame ("the
/// memory" of the takings' line; release logs of 2026-11-30, 9,300 draws).
/// In one of them the same scene made none and spent 0.0 ms there until the
/// pressure began, and 5 to 16 ms from the next second on. What is let go
/// and made again at once frees nothing; what lay unused through a whole
/// interval (the fewest spare bytes since the last trim, [`SPARE_LOW`])
/// still goes, and with commit critical everything does, as before.
///
/// With `VICTORY_AB` naming it (`crate::ab`), on and off while the title
/// runs: each trim reads it once.
fn spare_hot() -> bool {
    crate::asked_for!("VICTORY_SEND_SPARE_HOT")
}

/// Which of the spares, whose bytes are `sizes` in their order, a trim lets
/// go: from the first on until at most `floor` bytes are left; with `unused`
/// ([`spare_hot`]: the fewest bytes the spares held since the last trim) only
/// those that fit in what is left of it, so that as many bytes stay as some
/// taking wanted.
fn let_go(sizes: &[u64], floor: u64, unused: Option<u64>) -> Vec<usize> {
    let mut left: u64 = sizes.iter().sum();
    let mut unused = unused;
    let mut gone = Vec::new();
    for (i, &size) in sizes.iter().enumerate() {
        if left <= floor {
            break;
        }
        match &mut unused {
            Some(unused) if size > *unused => continue,
            Some(unused) => *unused -= size,
            None => {}
        }
        left -= size;
        gone.push(i);
    }
    gone
}

/// At most this much is kept (of the card's memory, with [`on_card`]); a
/// fraction of it on a small host: these sit in L0, and with under 24 GiB of
/// RAM the L0 caches of ours add up past the 8 GiB Windows gives the card
/// (issue #1520).
fn kept() -> u64 {
    match (on_card(), crate::residency::small_host_ram()) {
        (true, true) => 64 << 20,
        (true, false) => 256 << 20,
        (false, true) => 128 << 20,
        (false, false) => 768 << 20,
    }
}

/// Under host memory pressure the spares go down to a hot floor, all gone
/// when commit is critical (as the copy sources' spares are, `spare_trim_to`
/// in `host.rs`). The sweep calls this with the others.
pub(super) fn trim() {
    let critical = crate::residency::critical_commit();
    let floor = if critical { 0 } else { 16 << 20 };
    let hot = !critical && spare_hot();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let sizes: Vec<u64> = spare.iter().map(|m| m.size).collect();
    let unused = hot.then(|| SPARE_LOW.load(Ordering::Relaxed).min(sizes.iter().sum()));
    let gone = let_go(&sizes, floor, unused);
    fine_add(fine::TRIMMED, gone.len() as u64);
    // (From the last on: the places of those ahead stay.)
    let mut freed: Vec<Memory> = gone.iter().rev().map(|&i| spare.remove(i)).collect();
    SPARE_LOW.store(spare.iter().map(|m| m.size).sum(), Ordering::Relaxed);
    if !hot {
        // (Released under the lock, in their order, as before.)
        freed.reverse();
        freed.clear();
    }
    drop(spare);
    // With [`spare_hot`] outside it: a taking does not wait for the driver.
    drop(freed);
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Unset: on when the shared budget is small.
    *ON.get_or_init(|| match std::env::var_os("VICTORY_SEND_BAR") {
        Some(v) => v == "1",
        None => crate::residency::shared_is_small(),
    })
}

/// Whether submission send buffers use CPU write-back (`L0`) memory instead of
/// write-combined upload memory (`VICTORY_SEND_WB=1`; off by default). Large
/// send buffers (16–64 MiB) can evict hotter CPU working sets from L3 when
/// write-back cached, so write-combined upload memory remains the default.
fn writeback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_WB").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            let memory = spare.swap_remove(i);
            SPARE_LOW.fetch_min(spare.iter().map(|m| m.size).sum(), Ordering::Relaxed);
            let last = spare.is_empty();
            drop(spare);
            if last && spare_ready() {
                ask_ready();
            }
            return Some(memory);
        }
        // (None fits: what lies there is not what this taking wanted, and
        // stays counted as unused.)
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(LEAST).next_power_of_two();
    fine_add(fine::MADE, 1);
    fine_add(fine::MADE_BYTES, size);
    if spare_ready() {
        ask_ready();
    }
    make(host, size)
}

/// The least bytes of a memory.
const LEAST: u64 = 8 << 20;

/// Whether a thread of its own keeps spares ready, so that a taking finds
/// one and does not make it (`VICTORY_SEND_SPARE_READY=1`; off by default).
///
/// A taking that finds no spare makes its memory where it stands, on the
/// submitting thread: 20 to 57 ms for 8 MiB while the PC's memory is short
/// (see [`spare_hot`], which keeps the spares from going; this is for the
/// ones that are still wanting: after a trim with that switch off, and when
/// more are in the air than before). When a taking takes the last spare, or
/// has to make one, the thread is told, and makes memories of [`LEAST`] bytes
/// until [`READY`] lie spare (16 MiB: what a pressured trim leaves in any
/// case); not while commit is critical. A taking of more than [`LEAST`] bytes
/// still makes its own if none fits.
///
/// With `VICTORY_AB` naming it (`crate::ab`), on and off while the title
/// runs: each taking reads it.
fn spare_ready() -> bool {
    crate::asked_for!("VICTORY_SEND_SPARE_READY")
}

/// How many spares [`spare_ready`] keeps.
const READY: usize = 2;

/// Whether [`keep_ready`] has been asked and has not looked since.
static READY_ASKED: (Mutex<bool>, std::sync::Condvar) = (Mutex::new(false), std::sync::Condvar::new());

/// Tells the thread of [`spare_ready`] (started at the first call) to look.
fn ask_ready() {
    static STARTED: OnceLock<bool> = OnceLock::new();
    // (A thread that is not there is only missed: takings make their own.)
    if !*STARTED.get_or_init(|| std::thread::Builder::new().name("victory-send-spare".into()).spawn(keep_ready).is_ok()) {
        return;
    }
    *READY_ASKED.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
    READY_ASKED.1.notify_one();
}

/// The thread of [`spare_ready`].
fn keep_ready() {
    loop {
        {
            let mut asked = READY_ASKED.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*asked {
                asked = READY_ASKED.1.wait(asked).unwrap_or_else(|e| e.into_inner());
            }
            *asked = false;
        }
        let Some(host) = host() else {
            continue;
        };
        ready_now(host);
    }
}

/// Makes memories of [`LEAST`] bytes until [`READY`] lie spare (every spare
/// holds that much or more); returns how many it made.
fn ready_now(host: &Host) -> usize {
    let mut made = 0;
    while SPARE.lock().unwrap_or_else(|e| e.into_inner()).len() < READY && !crate::residency::critical_commit() {
        let Some(memory) = make(host, LEAST) else {
            break;
        };
        fine_add(fine::READIED, 1);
        give_back(memory);
        made += 1;
    }
    made
}

/// A new memory of `size` bytes.
fn make(host: &Host, size: u64) -> Option<Memory> {
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => {
            let (b, d, _) = host.upload_buffer_maybe_wb(size, writeback())?;
            (b, d)
        }
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes; which of the submission's one list of runs, [`runs_of`], not a
/// list a copy: upstream PR #2587, steven-seagull27), and its pairs (where
/// in the memory, how many).
struct Copy {
    runs_start: usize,
    runs_len: usize,
    pairs: (u64, u32),
    /// Long runs (offset, bytes) that go up straight out of the CPU side's
    /// staging buffer, `direct`, at the same offset, not out of the memory
    /// ([`own_copied`]); empty otherwise.
    direct_runs: Vec<(usize, usize)>,
    direct: Option<ID3D12Resource>,
}

/// The runs of `copy` among `runs`, every copy's one after another.
#[inline]
fn runs_of<'a>(runs: &'a [(usize, u64, usize)], copy: &Copy) -> &'a [(usize, u64, usize)] {
    &runs[copy.runs_start..copy.runs_start + copy.runs_len]
}

/// The barriers [`Own::record`] gathers, kept by the thread from one
/// recording to the next (upstream PR #2587); let go when they grew past
/// [`BARRIERS_KEPT`].
#[derive(Default)]
struct Barriers {
    first: Vec<D3D12_RESOURCE_BARRIER>,
    last: Vec<D3D12_RESOURCE_BARRIER>,
}

const BARRIERS_KEPT: usize = 4096;

thread_local! {
    static BARRIERS: std::cell::Cell<Option<Barriers>> = const { std::cell::Cell::new(None) };
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Every copy's runs ([`runs_of`]).
    runs: Vec<(usize, u64, usize)>,
    used: u64,
    /// The long runs, still being copied on the kept threads
    /// ([`beside`]); [`Own::copied`] waits for them.
    copying: std::sync::Mutex<Option<crate::shadow::Beside>>,
}

/// Whether a submission's long runs are copied into its memory on the kept
/// threads while the submitting thread records the list that sends them,
/// and waited for before that list is handed to the card or the memory is
/// read (`VICTORY_SEND_BESIDE=1`; off by default: copied before the list is
/// recorded).
///
/// This fork's `VICTORY_CARD_COPY_WIDE=1` (`crate::shadow::card_copy_wide`,
/// A/B-able with `VICTORY_AB` in diagnostics builds) asks for the same: the
/// fork's own path for it (runs and pairs as jobs for the kept threads) gave
/// way to this one in the merge with upstream.
fn beside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::shadow::card_copy_wide() || *ON.get_or_init(|| crate::switch::on("VICTORY_SEND_BESIDE"))
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;
/// Minimum number of long runs to parallelize even when each is small.
const PARALLEL_COPY_MIN_RUNS: usize = 64;
/// Minimum bytes for the many-small-runs path to create at least two tasks.
const PARALLEL_COPY_SMALL_BYTES: u64 = COPY_TASK_BYTES as u64 + 1;

fn parallel_copy_work(beside: bool, moves: usize, total_run_bytes: u64, scatter: bool) -> bool {
    !beside
        && moves > 0
        && (scatter
            || total_run_bytes >= PARALLEL_COPY_MIN_BYTES
            || (moves >= PARALLEL_COPY_MIN_RUNS && total_run_bytes >= PARALLEL_COPY_SMALL_BYTES))
}

/// Slices large copy runs into [`COPY_TASK_BYTES`] pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`]
/// so parallel workers fill upload memory concurrently without fine-grained
/// claiming overhead.
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::with_capacity(moves.len());
    let mut tasks = Vec::new();
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > COPY_TASK_BYTES {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, COPY_TASK_BYTES));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += COPY_TASK_BYTES;
            to += COPY_TASK_BYTES;
            len -= COPY_TASK_BYTES;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > COPY_TASK_BYTES {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
    (pieces, tasks)
}

/// Whether a submission's sends are taken out of the CPU sides the quick way
/// (`VICTORY_SEND_QUICK=1`; off by default; with `VICTORY_AB` in builds with
/// `ab` or `diagnostics` it changes while the title runs, at any submission:
/// each taking reads it once, and both ways lay the bytes out alike).
///
/// The taking was 15-16 ms a frame of the submitting thread in the city
/// (runs 121-124: 52 MB in 880 runs and 66,000 words a frame, 15 submissions),
/// some 3 GB/s, where copying into write-combined memory goes at 17-26 GB/s
/// on one thread of the 9800X3D (2026-11-30). Each submission's pieces were
/// jobs on `crate::land::each_under`'s threads, whose turn other threads take
/// for the title's bytes under flights' writes and for the steps' slots, and
/// any submission with a single word to store went there however little it
/// sent. The quick way:
/// - its jobs go to threads of their own (`crate::land::each_send`,
///   `VICTORY_SEND_THREADS`), whose calling thread waits awake for the last
///   job (`VICTORY_SEND_SPIN`) instead of sleeping on a condition variable;
/// - a submission of less than [`QUICK_ALONE`] of work is done on the
///   submitting thread, with no helper woken;
/// - the jobs are fewer and even: about three a thread, each 64 KiB to
///   1 MiB of runs, or of pairs weighed by [`PAIR_WEIGHT`], runs cut on
///   4 KiB lines of the memory;
/// - runs go into write-combined memory by aligned 32-byte stores (AVX2)
///   where the CPU has them.
///
/// `send_taking_speed` (a city frame's sends: 44 MB in 2,184 runs, 110,000
/// words in 15,300 ranges, into write-combined memory; three rounds, with a
/// game test running on the same machine, so the numbers spread): the way
/// before 3.1-8.0 ms a frame, and 4.6-10.8 ms with other threads at
/// `each_under` as in the game, 2.0-5.0 ms of it before the submitting
/// thread's first job; the quick way 2.8-5.0 and 3.0-5.6 ms, 0.5-1.6 ms
/// before its first job. The best frame is 1.9-2.4 ms either way: the
/// copying itself, some 9 ms of threads' time, is bound by the memory's
/// bandwidth. Nothing here reads write-combined memory: the copies' CPU
/// sides are write-back, and the memory is only written, a job's part of it
/// from front to back.
///
/// The layout of the memory ([`lay_out`]) and so the list that sends it are
/// the same either way; only how its bytes get there differs (tested byte
/// for byte against the way before, `quick_takes_the_same_bytes_as_before`).
pub(crate) fn quick() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_SEND_QUICK") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_QUICK").is_some_and(|v| v == "1"))
}

/// The fine timers of the taking, per frame in [`line`]; numbered by [`fine`].
static FINE: [std::sync::atomic::AtomicU64; fine::COUNT] = [const { std::sync::atomic::AtomicU64::new(0) }; fine::COUNT];

/// What each of [`FINE`] counts since the last line.
mod fine {
    /// Takings that sent something.
    pub(super) const TAKES: usize = 0;
    /// Nanoseconds laying the memory out ([`super::lay_out`]).
    pub(super) const PLAN: usize = 1;
    /// Nanoseconds finding or making the memory ([`super::memory`]).
    pub(super) const MEMORY: usize = 2;
    /// Memories made, not found among the spares, and their bytes.
    pub(super) const MADE: usize = 3;
    pub(super) const MADE_BYTES: usize = 4;
    /// Nanoseconds making the lists of pieces and jobs.
    pub(super) const PIECES: usize = 5;
    /// Calls that spread jobs over threads, and nanoseconds in them.
    pub(super) const CALLS: usize = 6;
    pub(super) const WALL: usize = 7;
    /// Of those: nanoseconds before the calling thread's first job (the
    /// pool's turn, waking the helpers), and after its last (the helpers'
    /// last jobs).
    pub(super) const BEFORE: usize = 8;
    pub(super) const AFTER: usize = 9;
    /// Nanoseconds in jobs on all threads: copying runs; storing pairs.
    pub(super) const COPYING: usize = 10;
    pub(super) const PAIRING: usize = 11;
    /// Jobs on the calling thread, and on helpers.
    pub(super) const MINE: usize = 12;
    pub(super) const HELPED: usize = 13;
    /// Nanoseconds copying runs on the calling thread outside jobs.
    pub(super) const ALONE: usize = 14;
    /// Quick takings done with no helper.
    pub(super) const INLINE: usize = 15;
    /// Nanoseconds recording the sends ([`super::Own::record`]).
    pub(super) const RECORD: usize = 16;
    /// Nanoseconds of the takings in all.
    pub(super) const TOTAL: usize = 17;
    /// Spares the sweep's trims let go ([`super::trim`]).
    pub(super) const TRIMMED: usize = 18;
    /// Memories made by the thread that keeps spares ready
    /// ([`super::spare_ready`]).
    pub(super) const READIED: usize = 19;
    pub(super) const COUNT: usize = 20;
}

fn fine_add(at: usize, value: u64) {
    FINE[at].fetch_add(value, Ordering::Relaxed);
}

fn nanos(d: std::time::Duration) -> u64 {
    d.as_nanos() as u64
}

/// The line of [`FINE`], per frame: called at each frame-rate line with its
/// frames.
pub(super) fn line(frames: f64) {
    let f: [f64; fine::COUNT] = std::array::from_fn(|i| FINE[i].swap(0, Ordering::Relaxed) as f64);
    if f[fine::TAKES] == 0.0 || frames <= 0.0 {
        return;
    }
    let ms = |v: f64| v / frames / 1e6;
    let per = |v: f64| v / frames;
    tracing::info!(
        "the taking of sends out of the CPU sides, per frame (VICTORY_SEND_QUICK is {}): {:.1} takings, {:.2} ms in all; \
         laying out {:.2} ms, the memory {:.2} ms ({:.2} made, {:.1} MB), lists of pieces and jobs {:.2} ms, runs copied on the \
         submitting thread outside jobs {:.2} ms; {:.1} spreads over threads ({:.1} quick takings with no helper), {:.2} ms in \
         them, of it {:.2} ms before the submitting thread's first job (the pool's turn and the wake) and {:.2} ms after its last \
         (the helpers' last jobs); in jobs on all threads copying {:.2} ms and storing pairs {:.2} ms ({:.0} jobs on the \
         submitting thread, {:.0} on helpers); recording the sends {:.2} ms; {:.2} spare memories let go by the sweep's trims \
         (VICTORY_SEND_SPARE_HOT is {}), {:.2} made beside by the thread that keeps spares ready (VICTORY_SEND_SPARE_READY \
         is {})",
        if quick() { "on" } else { "off" },
        per(f[fine::TAKES]),
        ms(f[fine::TOTAL]),
        ms(f[fine::PLAN]),
        ms(f[fine::MEMORY]),
        per(f[fine::MADE]),
        per(f[fine::MADE_BYTES]) / (1 << 20) as f64,
        ms(f[fine::PIECES]),
        ms(f[fine::ALONE]),
        per(f[fine::CALLS]),
        per(f[fine::INLINE]),
        ms(f[fine::WALL]),
        ms(f[fine::BEFORE]),
        ms(f[fine::AFTER]),
        ms(f[fine::COPYING]),
        ms(f[fine::PAIRING]),
        per(f[fine::MINE]),
        per(f[fine::HELPED]),
        ms(f[fine::RECORD]),
        per(f[fine::TRIMMED]),
        if spare_hot() { "on: only those no taking wanted since the trim before" } else { "off: all but 16 MiB" },
        per(f[fine::READIED]),
        if spare_ready() { "on" } else { "off" },
    );
    let direct = DIRECT.swap(0, Ordering::Relaxed);
    if own_copied() || direct != 0 {
        tracing::info!(
            "sends straight out of the CPU sides (VICTORY_SEND_OWN_COPIED), per frame: {:.1} MB",
            direct as f64 / frames / (1 << 20) as f64
        );
    }
}

/// Where a submission's bytes lie in its memory: each copy's runs and pairs,
/// the pieces of pairs as jobs (the copy's number, its ranges `[start, end)`,
/// where the piece's pairs begin among the copy's), and what it all comes to.
struct Layout {
    copies: Vec<Copy>,
    /// Every copy's runs, one after another ([`runs_of`]).
    run_list: Vec<(usize, u64, usize)>,
    chunks: Vec<(usize, usize, usize, u64)>,
    run_bytes: u64,
    runs: usize,
    words: u64,
    used: u64,
}

/// Lays out the sends of copies whose changed ranges are `ranges`: runs in
/// the order given, each on 16 bytes, then the copy's pairs.
#[cfg_attr(not(test), allow(dead_code))]
fn lay_out(ranges: &[&[(usize, usize)]]) -> Layout {
    lay_out_with(ranges, &[])
}

/// [`lay_out`], the long runs of copies `direct` marks (missing: none) left
/// out of the memory: they go up straight out of the copy's CPU side
/// ([`own_copied`]), and only their pairs are laid out.
fn lay_out_with(ranges: &[&[(usize, usize)]], direct: &[bool]) -> Layout {
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(ranges.len());
    let mut run_list: Vec<(usize, u64, usize)> = Vec::new();
    let mut chunks: Vec<(usize, usize, usize, u64)> = Vec::new();
    let mut run_bytes = 0u64;
    let mut words_all = 0u64;
    for (dirty_idx, ranges) in ranges.iter().enumerate() {
        let is_direct = direct.get(dirty_idx).copied().unwrap_or(false);
        let runs_start = run_list.len();
        let mut direct_runs = Vec::new();
        let mut words = 0usize;
        let mut chunk_start = 0usize;
        let mut chunk_words = 0usize;
        let mut chunk_rel_words = 0usize;
        for (idx, &(a, b)) in ranges.iter().enumerate() {
            let len = b - a;
            if short(a, len) {
                let w = len / 4;
                words += w;
                chunk_words += w;
            } else if is_direct {
                direct_runs.push((a, len));
            } else {
                run_list.push((a, at, len));
                at += (len as u64).next_multiple_of(16);
                run_bytes += len as u64;
            }
            if idx + 1 - chunk_start == RUNS_AT_A_TIME || idx + 1 == ranges.len() {
                if chunk_words > 0 {
                    chunks.push((dirty_idx, chunk_start, idx + 1, (chunk_rel_words * 8) as u64));
                    chunk_rel_words += chunk_words;
                    chunk_words = 0;
                }
                chunk_start = idx + 1;
            }
        }
        words_all += words as u64;
        copies.push(Copy { runs_start, runs_len: run_list.len() - runs_start, pairs: (at, words as u32), direct_runs, direct: None });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    let runs = run_list.len();
    Layout { copies, run_list, chunks, run_bytes, runs, words: words_all, used: at }
}

/// Stores the pairs (offset, the word there) of the short ones of `ranges`
/// of the copy whose CPU side is at `from`, one after another from `to`.
///
/// # Safety
/// `from` maps the copy, and nothing else writes it in these ranges while
/// this runs (its CPU side, which the thread that asked, and waits, alone
/// writes there); `to` has room for every pair, 4-byte aligned, and no other
/// thread writes there.
unsafe fn store_pairs(from: usize, ranges: &[(usize, usize)], to: usize) {
    let mut to = to as *mut [u32; 2];
    for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
        for offset in (a..b).step_by(4) {
            // SAFETY: the caller's: inside the copy's mapping, and inside
            // the room for the pairs.
            unsafe {
                let word = ((from + offset) as *const u32).read_unaligned();
                to.write([offset as u32, word]);
                to = to.add(1);
            }
        }
    }
}

/// What a job did, for its time.
#[derive(Clone, Copy)]
enum Kind {
    Runs,
    Pairs,
}

/// Which threads a taking spreads its jobs over.
#[derive(Clone, Copy)]
enum Threads {
    /// `crate::land::each_under`'s, shared (the way before).
    Under,
    /// `crate::land::each_send`'s, the taking's own ([`quick`]).
    Send,
}

std::thread_local! {
    /// Whether this thread is in [`spread`] as the one that called it.
    static SPREADING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Calls `job` with every number below `count`, on `threads` and this one,
/// and times it in [`FINE`].
fn spread(threads: Threads, count: usize, job: &(dyn Fn(usize) -> Kind + Sync)) {
    if count == 0 {
        return;
    }
    let began = std::time::Instant::now();
    let first = std::sync::atomic::AtomicU64::new(u64::MAX);
    let last = std::sync::atomic::AtomicU64::new(0);
    let timed = |i: usize| {
        let start = std::time::Instant::now();
        let kind = job(i);
        let end = std::time::Instant::now();
        fine_add(
            match kind {
                Kind::Runs => fine::COPYING,
                Kind::Pairs => fine::PAIRING,
            },
            nanos(end.saturating_duration_since(start)),
        );
        if SPREADING.get() {
            fine_add(fine::MINE, 1);
            first.fetch_min(nanos(start.saturating_duration_since(began)), Ordering::Relaxed);
            last.fetch_max(nanos(end.saturating_duration_since(began)), Ordering::Relaxed);
        } else {
            fine_add(fine::HELPED, 1);
        }
    };
    let was = SPREADING.replace(true);
    if count == 1 {
        timed(0);
    } else {
        match threads {
            Threads::Under => crate::land::each_under(count, &timed),
            Threads::Send => crate::land::each_send(count, &timed),
        }
        let wall = nanos(began.elapsed());
        let first = first.load(Ordering::Relaxed);
        fine_add(fine::CALLS, 1);
        fine_add(fine::WALL, wall);
        fine_add(fine::BEFORE, if first == u64::MAX { wall } else { first });
        fine_add(fine::AFTER, wall.saturating_sub(last.load(Ordering::Relaxed)));
    }
    SPREADING.set(was);
}

/// The taking as it was before [`quick`]: into `data`, the memory laid out
/// as `layout`, from the copies' CPU sides at `from`, their changed ranges
/// `ranges`. With `beside`, the long runs go on being copied on the kept
/// threads ([`crate::shadow::copy_beside`]); that is given back.
fn fill_before(
    layout: &Layout,
    from: &[usize],
    ranges: &[&[(usize, usize)]],
    data: usize,
    beside: bool,
) -> Option<crate::shadow::Beside> {
    let listing = std::time::Instant::now();
    let mut moves: Vec<(usize, usize, usize)> = Vec::with_capacity(layout.runs);
    for (copy, &from) in layout.copies.iter().zip(from) {
        moves.extend(runs_of(&layout.run_list, copy).iter().map(|&(a, to, n)| (from + a, data + to as usize, n)));
    }
    let work: Vec<(usize, &[(usize, usize)], usize)> = layout
        .chunks
        .iter()
        .map(|&(i, start, end, rel_bytes)| (from[i], &ranges[i][start..end], data + layout.copies[i].pairs.0 as usize + rel_bytes as usize))
        .collect();
    let run_scatter = |i: usize| {
        let (from, ranges, to) = work[i];
        // SAFETY: inside the copy's mapping (its CPU side, which the thread
        // that asked, and waits, alone writes in these ranges) and inside
        // the memory, which has room for every pair, a piece of work's
        // behind the last one's.
        unsafe { store_pairs(from, ranges, to) };
        Kind::Pairs
    };
    let parallelize_copies = parallel_copy_work(beside, moves.len(), layout.run_bytes, !work.is_empty());
    // (This fork's line of the taking, `crate::shadow::wide_line`: on the
    // submitting thread when neither spread nor beside.)
    crate::shadow::card_copy_done(!parallelize_copies && !beside, moves.len(), layout.run_bytes as usize);
    if parallelize_copies {
        let (copy_pieces, copy_tasks) = pack_copy_tasks(&moves);
        fine_add(fine::PIECES, nanos(listing.elapsed()));
        let n_scatter = work.len();
        let total_tasks = n_scatter + copy_tasks.len();
        let one = |i: usize| {
            if i < n_scatter {
                run_scatter(i)
            } else {
                let (lo, hi) = copy_tasks[i - n_scatter];
                for &(from, to, len) in &copy_pieces[lo..hi] {
                    // SAFETY: disjoint non-overlapping destination slices in
                    // `memory.data` and read-only CPU-side source mappings.
                    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
                }
                Kind::Runs
            }
        };
        spread(Threads::Under, total_tasks, &one);
        return None;
    }
    fine_add(fine::PIECES, nanos(listing.elapsed()));
    spread(Threads::Under, work.len(), &run_scatter);
    if beside {
        return Some(crate::shadow::copy_beside(moves));
    }
    let alone = std::time::Instant::now();
    for &(from, to, len) in &moves {
        // SAFETY: inside the CPU-side mapping and `memory.data`.
        unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
    }
    fine_add(fine::ALONE, nanos(alone.elapsed()));
    None
}

/// A job of the quick taking: the pieces of runs `[lo, hi)`; or the pairs of
/// copy `c`'s ranges `[lo, hi)`, stored from `to`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Job {
    Runs(usize, usize),
    Pairs(usize, usize, usize, usize),
}

/// What a word stored as a pair weighs against a byte of runs, for even
/// jobs: a read where it lies and 8 bytes stored.
const PAIR_WEIGHT: u64 = 16;

/// Below this weight a quick taking is done on the submitting thread alone:
/// some 25 us at the speed of one thread, less than waking helpers and
/// waiting for them.
const QUICK_ALONE: u64 = 384 << 10;

/// The weight of each job of a taking of `weight` over `threads`: about three
/// a thread, 64 KiB to 1 MiB.
fn job_weight(weight: u64, threads: usize) -> usize {
    (weight / (threads as u64 * 3).max(1)).clamp(64 << 10, 1 << 20) as usize
}

/// The quick taking's pieces of runs (from, to, bytes) and its jobs, pairs
/// first; `target` the weight of a job.
fn quick_jobs(layout: &Layout, from: &[usize], ranges: &[&[(usize, usize)]], data: usize, target: usize) -> (Vec<(usize, usize, usize)>, Vec<Job>) {
    let mut jobs = Vec::new();
    let words_a_job = (target / PAIR_WEIGHT as usize).max(1);
    for (c, copy) in layout.copies.iter().enumerate() {
        if copy.pairs.1 == 0 {
            continue;
        }
        let base = data + copy.pairs.0 as usize;
        let (mut lo, mut before, mut words) = (0usize, 0usize, 0usize);
        for (k, &(a, b)) in ranges[c].iter().enumerate() {
            if short(a, b - a) {
                words += (b - a) / 4;
                if words >= words_a_job {
                    jobs.push(Job::Pairs(c, lo, k + 1, base + before * 8));
                    before += words;
                    words = 0;
                    lo = k + 1;
                }
            }
        }
        if words > 0 {
            jobs.push(Job::Pairs(c, lo, ranges[c].len(), base + before * 8));
        }
    }
    let mut pieces = Vec::with_capacity(layout.runs + layout.run_bytes as usize / target + 1);
    let (mut lo, mut bytes) = (0usize, 0usize);
    for (copy, &from) in layout.copies.iter().zip(from) {
        for &(a, to, len) in runs_of(&layout.run_list, copy) {
            let (mut f, mut t, mut n) = (from + a, data + to as usize, len);
            while n > 0 {
                let mut part = n.min(target.saturating_sub(bytes).max(1));
                if part < n {
                    // (Cut on a 4 KiB line of the memory, so that no two
                    // threads write one line.)
                    let end = (t + part) & !4095;
                    part = if end > t { end - t } else { ((t | 4095) + 1 - t).min(n) };
                }
                pieces.push((f, t, part));
                bytes += part;
                f += part;
                t += part;
                n -= part;
                if bytes >= target {
                    jobs.push(Job::Runs(lo, pieces.len()));
                    lo = pieces.len();
                    bytes = 0;
                }
            }
        }
    }
    if lo < pieces.len() {
        jobs.push(Job::Runs(lo, pieces.len()));
    }
    (pieces, jobs)
}

/// Copies `len` bytes from `from` to `to`, which is write-combined memory:
/// 32 bytes at a time, stored aligned, with AVX2 (else as `memcpy` does).
///
/// # Safety
/// Both ranges are mapped, readable and writable, and do not overlap.
unsafe fn copy_into_combined(from: *const u8, to: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len >= 256 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the caller's; AVX2 is there.
        unsafe { copy_avx2(from, to, len) };
        return;
    }
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(from, to, len) };
}

/// [`copy_into_combined`] with AVX2: the head up to `to`'s 32-byte line,
/// then four aligned stores a step, then the tail.
///
/// # Safety
/// As [`copy_into_combined`], on a CPU with AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2(from: *const u8, to: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_store_si256};
    let head = (to as usize).wrapping_neg() & 31;
    // SAFETY: the caller's: every offset below `len` is inside both ranges,
    // and the stores are on 32-byte lines of `to`.
    unsafe {
        std::ptr::copy_nonoverlapping(from, to, head);
        let mut i = head;
        while i + 128 <= len {
            let a = _mm256_loadu_si256(from.add(i).cast::<__m256i>());
            let b = _mm256_loadu_si256(from.add(i + 32).cast::<__m256i>());
            let c = _mm256_loadu_si256(from.add(i + 64).cast::<__m256i>());
            let d = _mm256_loadu_si256(from.add(i + 96).cast::<__m256i>());
            _mm256_store_si256(to.add(i).cast::<__m256i>(), a);
            _mm256_store_si256(to.add(i + 32).cast::<__m256i>(), b);
            _mm256_store_si256(to.add(i + 64).cast::<__m256i>(), c);
            _mm256_store_si256(to.add(i + 96).cast::<__m256i>(), d);
            i += 128;
        }
        while i + 32 <= len {
            let a = _mm256_loadu_si256(from.add(i).cast::<__m256i>());
            _mm256_store_si256(to.add(i).cast::<__m256i>(), a);
            i += 32;
        }
        std::ptr::copy_nonoverlapping(from.add(i), to.add(i), len - i);
    }
}

/// The quick taking ([`quick`]) into `data`, laid out as `layout`; `combined`:
/// the memory is write-combined; a taking of less than `alone_below` of work
/// is done on this thread alone. Whether it was.
fn fill_quick(layout: &Layout, from: &[usize], ranges: &[&[(usize, usize)]], data: usize, combined: bool, alone_below: u64) -> bool {
    let listing = std::time::Instant::now();
    let threads = crate::land::send_threads();
    let weight = layout.run_bytes + layout.words * PAIR_WEIGHT;
    let alone = weight < alone_below || threads < 2;
    let target = if alone { usize::MAX >> 1 } else { job_weight(weight, threads) };
    let (pieces, jobs) = quick_jobs(layout, from, ranges, data, target);
    fine_add(fine::PIECES, nanos(listing.elapsed()));
    crate::shadow::card_copy_done(alone, layout.runs, layout.run_bytes as usize);
    let one = |i: usize| match jobs[i] {
        Job::Runs(lo, hi) => {
            for &(from, to, len) in &pieces[lo..hi] {
                // SAFETY: a piece of a run, inside the copy's CPU side
                // (read only) and inside the memory, where no other piece
                // lies.
                unsafe {
                    if combined {
                        copy_into_combined(from as *const u8, to as *mut u8, len);
                    } else {
                        std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len);
                    }
                }
            }
            Kind::Runs
        }
        Job::Pairs(c, lo, hi, to) => {
            // SAFETY: as in `fill_before`: the pairs of these ranges lie
            // from `to`, behind those of the ranges before them.
            unsafe { store_pairs(from[c], &ranges[c][lo..hi], to) };
            Kind::Pairs
        }
    };
    if alone {
        fine_add(fine::INLINE, 1);
        for i in 0..jobs.len() {
            let start = std::time::Instant::now();
            let kind = one(i);
            fine_add(
                match kind {
                    Kind::Runs => fine::COPYING,
                    Kind::Pairs => fine::PAIRING,
                },
                nanos(start.elapsed()),
            );
        }
        fine_add(fine::MINE, jobs.len() as u64);
    } else {
        spread(Threads::Send, jobs.len(), &one);
    }
    alone
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    let ranges: Vec<&[(usize, usize)]> = dirty.iter().map(|(_, r)| r.as_slice()).collect();
    let mut direct = direct_of(dirty);
    let marks: Vec<bool> = direct.iter().map(Option::is_some).collect();
    let mut layout = lay_out_with(&ranges, &marks);
    let laid = std::time::Instant::now();
    fine_add(fine::PLAN, nanos(laid.saturating_duration_since(began)));
    // (Nothing in the memory: with direct runs only, no own memory at all,
    // and the caller sends every copy out of its CPU side, as without it.)
    if layout.used == 0 {
        return None;
    }
    for (copy, staging) in layout.copies.iter_mut().zip(&mut direct) {
        if !copy.direct_runs.is_empty() {
            DIRECT.fetch_add(copy.direct_runs.iter().map(|&(_, n)| n as u64).sum(), Ordering::Relaxed);
            copy.direct = staging.take();
        }
    }
    let memory = memory(host, layout.used)?;
    fine_add(fine::MEMORY, nanos(laid.elapsed()));
    let from: Vec<usize> = dirty.iter().map(|(shadow, _)| shadow.card_data() as usize).collect();
    STATS[0].fetch_add(layout.run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(layout.runs as u64, Ordering::Relaxed);
    crate::shadow::CARD_COPY[0].fetch_add(1, Ordering::Relaxed);
    let copying = if quick() {
        fill_quick(&layout, &from, &ranges, memory.data, !writeback(), QUICK_ALONE);
        None
    } else {
        fill_before(&layout, &from, &ranges, memory.data, beside())
    };
    STATS[2].fetch_add(layout.words, Ordering::Relaxed);
    let took = began.elapsed();
    STATS[3].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    crate::shadow::CARD_COPY[6].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    fine_add(fine::TAKES, 1);
    fine_add(fine::TOTAL, nanos(took));
    Some(Own { memory, copies: layout.copies, runs: layout.run_list, used: layout.used, copying: std::sync::Mutex::new(copying) })
}

impl Own {
    /// Used extent, including the packed scatter pairs, for the copy queue
    /// (the long runs copied first, [`Own::copied`]).
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        self.copied();
        (&self.memory.buffer, self.used)
    }

    /// Waits for the long runs still being copied into the memory; its time
    /// is counted with taking them.
    pub(super) fn copied(&self) {
        let copying = self.copying.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(copying) = copying {
            let began = std::time::Instant::now();
            copying.join();
            let waited = began.elapsed();
            STATS[3].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
            crate::shadow::CARD_COPY[5].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
            crate::shadow::CARD_COPY[6].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        let recording = std::time::Instant::now();
        let source = from.unwrap_or(&self.memory.buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let mut barriers = BARRIERS.with(|kept| kept.take()).unwrap_or_default();
        let Barriers { first, last } = &mut barriers;
        first.clear();
        last.clear();
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            let runs = runs_of(&self.runs, copy);
            for &(a, from, n) in runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
            }
            // Straight out of the CPU side ([`own_copied`]), at the same offsets.
            if let Some(staging) = &copy.direct {
                for &(a, n) in &copy.direct_runs {
                    // SAFETY: the caller's; live buffers (the copy holds its
                    // CPU side), ranges inside both.
                    unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, n as u64) };
                }
            }
            let copied = !runs.is_empty() || !copy.direct_runs.is_empty();
            let mut state = (looked(shadow) || copied).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_has_before();
            if let Some(was) = state
                && hashed
                && (copied || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                crate::barstat::rb(list, first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                crate::barstat::rb(list, last);
            }
        }
        first.clear();
        last.clear();
        if first.capacity() <= BARRIERS_KEPT && last.capacity() <= BARRIERS_KEPT {
            BARRIERS.with(|kept| kept.set(Some(barriers)));
        }
        fine_add(fine::RECORD, nanos(recording.elapsed()));
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.copied();
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::{
        COPY_TASK_BYTES, PARALLEL_COPY_MIN_BYTES, PARALLEL_COPY_MIN_RUNS, PARALLEL_COPY_SMALL_BYTES,
        pack_copy_tasks, parallel_copy_work,
    };

    /// A trim under pressure as before lets go from the first spare on down
    /// to the floor; with `VICTORY_SEND_SPARE_HOT` only what no taking wanted
    /// since the trim before, and never below the floor either.
    #[test]
    fn a_trim_keeps_the_spares_that_takings_wanted() {
        use super::let_go;
        const MIB: u64 = 1 << 20;
        let spares = [64 * MIB, 16 * MIB, 8 * MIB, 8 * MIB, 8 * MIB, 8 * MIB];
        // As before: the loop that removed the first while more than the
        // floor was left.
        let before = |sizes: &[u64], floor: u64| {
            let mut left: Vec<(usize, u64)> = sizes.iter().copied().enumerate().collect();
            let mut gone = Vec::new();
            while left.iter().map(|s| s.1).sum::<u64>() > floor && !left.is_empty() {
                gone.push(left.remove(0).0);
            }
            gone
        };
        for floor in [0, 8 * MIB, 16 * MIB, 24 * MIB, 200 * MIB] {
            assert_eq!(let_go(&spares, floor, None), before(&spares, floor), "floor {floor}");
        }
        assert_eq!(let_go(&[], 16 * MIB, None), Vec::<usize>::new());
        // Every spare was taken at some time since the last trim: all stay.
        assert_eq!(let_go(&spares, 16 * MIB, Some(0)), Vec::<usize>::new());
        // The big one and one small one lay there all the time.
        assert_eq!(let_go(&spares, 16 * MIB, Some(72 * MIB)), vec![0, 2]);
        // 24 MiB unused: the first ones that fit in it, not the 64 MiB one.
        assert_eq!(let_go(&spares, 16 * MIB, Some(24 * MIB)), vec![1, 2]);
        // Nothing was taken: down to the floor, as before.
        let all: u64 = spares.iter().sum();
        assert_eq!(let_go(&spares, 16 * MIB, Some(all)), before(&spares, 16 * MIB));
        // Never more than was unused, never below the floor.
        for unused in (0..=all).step_by((4 * MIB) as usize) {
            let gone: u64 = let_go(&spares, 16 * MIB, Some(unused)).iter().map(|&i| spares[i]).sum();
            assert!(gone <= unused, "{gone} of {unused}");
            let none = let_go(&spares, all, Some(unused));
            assert!(none.is_empty());
        }
    }

    /// `VICTORY_SEND_SPARE_READY`: what the thread makes is found by the next
    /// taking, which makes none of its own; and it makes no more than are
    /// wanting. Also what making one costs here (`--nocapture`).
    #[test]
    fn a_spare_made_ready_is_what_a_taking_finds() {
        use super::{LEAST, READY, give_back, make, memory, ready_now};
        let Some(host) = crate::host::host() else {
            return;
        };
        let began = std::time::Instant::now();
        let one = make(host, LEAST).expect("a memory");
        println!("making a memory of 8 MiB: {:.2} ms", began.elapsed().as_secs_f64() * 1e3);
        assert_eq!(one.size, LEAST);
        give_back(one);
        assert!(ready_now(host) <= READY);
        // (Other tests take and give back beside this one: only what holds
        // whatever they do.)
        let taken = memory(host, 1).expect("a memory");
        assert!(taken.size >= LEAST);
        give_back(taken);
    }

    /// `VICTORY_SEND_OWN_COPIED`: a copy marked direct keeps its pairs in the
    /// memory and its long runs out of it, at their own offsets; the others
    /// are laid out as before.
    #[test]
    fn direct_copies_lay_out_only_their_pairs() {
        let ranges: Vec<Vec<(usize, usize)>> = vec![vec![(0, 8), (64, 4160)], vec![(16, 24), (1024, 9216)]];
        let ranges: Vec<&[(usize, usize)]> = ranges.iter().map(Vec::as_slice).collect();
        let all = super::lay_out(&ranges);
        let some = super::lay_out_with(&ranges, &[false, true]);
        assert_eq!(runs_of(&all.run_list, &all.copies[0]), runs_of(&some.run_list, &some.copies[0]));
        assert!(some.copies[0].direct_runs.is_empty());
        assert!(runs_of(&some.run_list, &some.copies[1]).is_empty());
        assert_eq!(some.copies[1].direct_runs, vec![(1024, 8192)]);
        assert_eq!(some.copies[1].pairs.1, 2);
        assert_eq!(some.words, all.words);
        assert_eq!(some.runs, 1);
        assert_eq!(some.run_bytes, 4096);
        assert!(some.used < all.used);
    }

    #[test]
    fn copied_lately_looks_at_blocks_of_recent_frames() {
        let mut all = std::collections::HashMap::new();
        all.insert(0x12_0000 >> 16, 100);
        assert!(super::copied_lately(&all, 100, 0x12_0010, 4));
        assert!(super::copied_lately(&all, 108, 0x11_fff0, 0x20));
        assert!(!super::copied_lately(&all, 109, 0x12_0010, 4));
        assert!(!super::copied_lately(&all, 100, 0x13_0000, 4));
        assert!(!super::copied_lately(&all, 100, 0x12_0000, 0));
    }

    #[test]
    fn parallel_copy_threshold_requires_multiple_tasks() {
        assert!(!parallel_copy_work(
            false,
            PARALLEL_COPY_MIN_RUNS,
            COPY_TASK_BYTES as u64,
            false
        ));
        assert!(parallel_copy_work(
            false,
            PARALLEL_COPY_MIN_RUNS,
            PARALLEL_COPY_SMALL_BYTES,
            false
        ));
        assert!(!parallel_copy_work(
            false,
            PARALLEL_COPY_MIN_RUNS - 1,
            PARALLEL_COPY_SMALL_BYTES,
            false
        ));
        assert!(parallel_copy_work(false, 1, PARALLEL_COPY_MIN_BYTES, false));
        assert!(parallel_copy_work(false, 1, 0, true));
        assert!(!parallel_copy_work(true, PARALLEL_COPY_MIN_RUNS, u64::MAX, true));
    }

    #[test]
    fn pack_copy_tasks_splits_large_and_groups_small() {
        let moves = vec![
            (0x1000, 0x2000, 4096),
            (0x3000, 0x4000, 8192),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES * 2 + 5000),
            (0x90_0000, 0xa0_0000, 1024),
        ];
        let (pieces, tasks) = pack_copy_tasks(&moves);
        assert!(tasks.len() >= 3);
        let mut covered = 0usize;
        let mut reconstructed = Vec::new();
        for &(lo, hi) in &tasks {
            assert!(lo < hi);
            assert_eq!(lo, covered);
            covered = hi;
            for &p in &pieces[lo..hi] {
                reconstructed.push(p);
            }
        }
        assert_eq!(covered, pieces.len());
        let expected_bytes: usize = moves.iter().map(|m| m.2).sum();
        let actual_bytes: usize = reconstructed.iter().map(|m| m.2).sum();
        assert_eq!(actual_bytes, expected_bytes);
        // Verify contiguous reconstruction of the large split move
        assert_eq!(reconstructed[2], (0x10_0000, 0x20_0000, COPY_TASK_BYTES));
        assert_eq!(reconstructed[3], (0x10_0000 + COPY_TASK_BYTES, 0x20_0000 + COPY_TASK_BYTES, COPY_TASK_BYTES));
        assert_eq!(reconstructed[4], (0x10_0000 + COPY_TASK_BYTES * 2, 0x20_0000 + COPY_TASK_BYTES * 2, 5000));
    }

    #[test]
    fn pack_copy_tasks_handles_empty_exact_and_zero_length() {
        let (pieces, tasks) = pack_copy_tasks(&[]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[(0x1000, 0x2000, 0), (0x3000, 0x4000, 0)]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[
            (0x1000, 0x2000, 0),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES),
            (0x30_0000, 0x40_0000, 0),
        ]);
        assert_eq!(pieces, vec![(0x10_0000, 0x20_0000, COPY_TASK_BYTES)]);
        assert_eq!(tasks, vec![(0, 1)]);
    }

    use super::*;

    /// A small generator of numbers for the patterns (xorshift).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }
    }

    /// Changed ranges of a copy of `len` bytes, sorted and apart: `short` of
    /// a few words (some not on words, so runs), `long` of up to `most`.
    fn ranges_of(rng: &mut Rng, len: usize, short: usize, long: usize, most: usize) -> Vec<(usize, usize)> {
        let mut wanted: Vec<(usize, usize)> = Vec::new();
        for _ in 0..short {
            let words = 1 + rng.below(16);
            let (at, n) = if rng.below(10) == 0 { (rng.below(len), 1 + rng.below(40)) } else { (rng.below(len / 4) * 4, words * 4) };
            wanted.push((at, (at + n).min(len)));
        }
        for _ in 0..long {
            let n = 257 + rng.below(most);
            let at = rng.below(len.saturating_sub(n).max(1));
            wanted.push((at, (at + n).min(len)));
        }
        wanted.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (a, b) in wanted {
            if a < b && out.last().is_none_or(|&(_, e)| a > e) {
                out.push((a, b));
            }
        }
        out
    }

    /// Memory for a taking, zeroed, on 16 bytes.
    fn zeroed(bytes: u64) -> Vec<u128> {
        vec![0u128; (bytes as usize).div_ceil(16)]
    }

    fn bytes_of(memory: &[u128]) -> &[u8] {
        // SAFETY: plain memory of that many bytes.
        unsafe { std::slice::from_raw_parts(memory.as_ptr().cast::<u8>(), memory.len() * 16) }
    }

    /// What the memory must hold, made apart from either taking.
    fn expected(layout: &Layout, sources: &[Vec<u8>], ranges: &[&[(usize, usize)]]) -> Vec<u8> {
        let mut out = vec![0u8; (layout.used as usize).next_multiple_of(16)];
        for (c, copy) in layout.copies.iter().enumerate() {
            for &(a, to, n) in runs_of(&layout.run_list, copy) {
                out[to as usize..][..n].copy_from_slice(&sources[c][a..a + n]);
            }
            let mut at = copy.pairs.0 as usize;
            for &(a, b) in ranges[c].iter().filter(|&&(a, b)| short(a, b - a)) {
                for offset in (a..b).step_by(4) {
                    out[at..at + 4].copy_from_slice(&(offset as u32).to_le_bytes());
                    out[at + 4..at + 8].copy_from_slice(&sources[c][offset..offset + 4]);
                    at += 8;
                }
            }
            assert_eq!(at, copy.pairs.0 as usize + copy.pairs.1 as usize * 8);
        }
        out
    }

    /// The quick taking stores the same bytes as the taking before, alone and
    /// spread, with and without the AVX2 copy, on random patterns: many short
    /// ranges, long ones, some cut over a job's end, copies with nothing.
    #[test]
    fn quick_takes_the_same_bytes_as_before() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for round in 0..24 {
            let copies = 1 + rng.below(6);
            let sources: Vec<Vec<u8>> = (0..copies)
                .map(|_| {
                    let len = (64 << 10) + rng.below(3 << 20);
                    (0..len).map(|_| rng.next() as u8).collect()
                })
                .collect();
            let wanted: Vec<Vec<(usize, usize)>> = sources
                .iter()
                .map(|s| {
                    if rng.below(5) == 0 {
                        Vec::new()
                    } else {
                        let short = if round % 3 == 0 { 5000 } else { rng.below(1500) };
                        let long = rng.below(40);
                        ranges_of(&mut rng, s.len(), short, long, if round % 2 == 0 { 300 << 10 } else { 8 << 10 })
                    }
                })
                .collect();
            let ranges: Vec<&[(usize, usize)]> = wanted.iter().map(Vec::as_slice).collect();
            let from: Vec<usize> = sources.iter().map(|s| s.as_ptr() as usize).collect();
            let layout = lay_out(&ranges);
            let want = expected(&layout, &sources, &ranges);
            let before = zeroed(layout.used);
            assert!(fill_before(&layout, &from, &ranges, before.as_ptr() as usize, false).is_none());
            assert!(bytes_of(&before) == want.as_slice(), "round {round}: the taking before");
            for (combined, alone_below) in [(false, u64::MAX), (true, u64::MAX), (false, 0), (true, 0)] {
                let quick = zeroed(layout.used);
                let alone = fill_quick(&layout, &from, &ranges, quick.as_ptr() as usize, combined, alone_below);
                assert_eq!(alone, alone_below == u64::MAX || crate::land::send_threads() < 2);
                assert!(
                    bytes_of(&quick) == bytes_of(&before),
                    "round {round}: quick (combined {combined}, alone below {alone_below}) differs"
                );
            }
        }
    }

    /// Every byte of every run is in exactly one piece, pieces of a job are
    /// cut on 4 KiB lines of the memory, and the pairs' jobs follow one
    /// another.
    #[test]
    fn quick_jobs_cover_each_byte_once() {
        let mut rng = Rng(42);
        let sources: Vec<Vec<u8>> = (0..3).map(|_| vec![0u8; 4 << 20]).collect();
        let wanted: Vec<Vec<(usize, usize)>> = sources.iter().map(|s| ranges_of(&mut rng, s.len(), 3000, 30, 900 << 10)).collect();
        let ranges: Vec<&[(usize, usize)]> = wanted.iter().map(Vec::as_slice).collect();
        let from: Vec<usize> = sources.iter().map(|s| s.as_ptr() as usize).collect();
        let layout = lay_out(&ranges);
        let data = 1usize << 40;
        let target = job_weight(layout.run_bytes + layout.words * PAIR_WEIGHT, 6);
        let (pieces, jobs) = quick_jobs(&layout, &from, &ranges, data, target);
        let mut runs: Vec<(usize, usize)> = pieces.iter().map(|&(_, to, n)| (to - data, n)).collect();
        runs.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for (to, n) in runs {
            match joined.last_mut() {
                Some((at, len)) if *at + *len == to => *len += n,
                _ => joined.push((to, n)),
            }
        }
        let mut laid: Vec<(usize, usize)> = layout.run_list.iter().map(|&(_, to, n)| (to as usize, n)).collect();
        laid.sort_unstable();
        let mut laid_joined: Vec<(usize, usize)> = Vec::new();
        for (to, n) in laid {
            match laid_joined.last_mut() {
                Some((at, len)) if *at + *len == to => *len += n,
                _ => laid_joined.push((to, n)),
            }
        }
        assert_eq!(joined, laid_joined);
        let mut next_piece = 0;
        for job in &jobs {
            if let Job::Runs(lo, hi) = *job {
                assert_eq!(lo, next_piece);
                assert!(hi > lo);
                next_piece = hi;
                // (A job's last piece ends on a line, or at its run's end.)
                let (_, to, n) = pieces[hi - 1];
                let ends_run = layout.run_list.iter().any(|&(_, t, len)| data + t as usize + len == to + n);
                assert!(ends_run || (to + n) % 4096 == 0, "a job ends inside a line");
            }
        }
        assert_eq!(next_piece, pieces.len());
        assert!(jobs.len() >= 6, "{} jobs", jobs.len());
    }

    /// Diagnostics: the taking of a city frame's sends (15 submissions, some
    /// 52 MB in 880 runs and 66,000 words in 16,500 ranges, as runs 121-124
    /// logged) into write-combined memory, the way before and the quick way,
    /// alone and with other threads taking `each_under`'s turn as the title's
    /// bytes under flights' writes and the steps' slots do. Run with
    /// `cargo test --release -p victory-gpu send_taking_speed -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    #[cfg(windows)]
    fn send_taking_speed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, PAGE_WRITECOMBINE, VirtualAlloc};
        const SUBMISSIONS: usize = 15;
        const FRAMES: usize = 40;
        let mut rng = Rng(7);
        // The copies' CPU sides: 24 of 8 MiB, write-back.
        let sources: Vec<Vec<u8>> = (0..24).map(|_| (0..8usize << 20).map(|i| (i * 31 + 7) as u8).collect()).collect();
        // Each submission: six copies, some 58 runs and 1,040 short ranges.
        let frame: Vec<(Vec<usize>, Vec<Vec<(usize, usize)>>)> = (0..SUBMISSIONS)
            .map(|_| {
                let picked: Vec<usize> = (0..6).map(|_| rng.below(sources.len())).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                let wanted = picked
                    .iter()
                    .map(|&c| {
                        let mut r = ranges_of(&mut rng, sources[c].len(), 1040 / picked.len(), 0, 0);
                        for _ in 0..58 / picked.len() + 1 {
                            // Long runs of 1 KiB to 256 KiB, most of them some tens of KiB.
                            let n = 1usize << (10 + rng.below(9));
                            let at = rng.below(sources[c].len() - n) & !15;
                            r.push((at, at + n));
                        }
                        r.sort_unstable();
                        let mut out: Vec<(usize, usize)> = Vec::new();
                        for (a, b) in r {
                            if out.last().is_none_or(|&(_, e)| a > e) {
                                out.push((a, b));
                            }
                        }
                        out
                    })
                    .collect();
                (picked, wanted)
            })
            .collect();
        let layouts: Vec<(Layout, Vec<usize>, Vec<&[(usize, usize)]>)> = frame
            .iter()
            .map(|(picked, wanted)| {
                let ranges: Vec<&[(usize, usize)]> = wanted.iter().map(Vec::as_slice).collect();
                let from: Vec<usize> = picked.iter().map(|&c| sources[c].as_ptr() as usize).collect();
                (lay_out(&ranges), from, ranges)
            })
            .collect();
        let bytes: u64 = layouts.iter().map(|(l, ..)| l.run_bytes).sum();
        let words: u64 = layouts.iter().map(|(l, ..)| l.words).sum();
        let ranges: usize = layouts.iter().map(|(_, _, r)| r.iter().map(|r| r.len()).sum::<usize>()).sum();
        let runs: usize = layouts.iter().map(|(l, ..)| l.runs).sum();
        println!(
            "a frame: {SUBMISSIONS} submissions, {:.1} MB in {runs} runs, {words} words, {ranges} ranges",
            bytes as f64 / (1 << 20) as f64
        );
        // The memories, write-combined as upload memory is: one a submission, 16 MiB each.
        let memories: Vec<usize> = (0..SUBMISSIONS)
            .map(|_| {
                // SAFETY: a fresh allocation of ours, never freed (a test).
                let p = unsafe { VirtualAlloc(std::ptr::null(), 16 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE) };
                assert!(!p.is_null());
                // SAFETY: inside the allocation.
                unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, 16 << 20) };
                p as usize
            })
            .collect();
        assert!(layouts.iter().all(|(l, ..)| l.used <= 16 << 20));
        let others = std::sync::atomic::AtomicBool::new(false);
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            // Others at `each_under`: 8 jobs of 150 us, every 1 ms or so.
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    if others.load(Ordering::Relaxed) {
                        crate::land::each_under(8, &|_| {
                            let t = std::time::Instant::now();
                            while t.elapsed() < std::time::Duration::from_micros(150) {
                                std::hint::spin_loop();
                            }
                        });
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            });
            for (round, contended) in [false, true, false, true, false, true].into_iter().enumerate() {
                println!("round {}", round / 2 + 1);
                others.store(contended, Ordering::Relaxed);
                for way in ["before", "quick memcpy", "quick avx2"] {
                    for f in &FINE {
                        f.store(0, Ordering::Relaxed);
                    }
                    let mut best = f64::MAX;
                    let mut all = 0.0;
                    for _ in 0..FRAMES {
                        let began = std::time::Instant::now();
                        for ((layout, from, ranges), &data) in layouts.iter().zip(&memories) {
                            let t = std::time::Instant::now();
                            match way {
                                "before" => {
                                    let _ = fill_before(layout, from, ranges, data, false);
                                }
                                "quick memcpy" => {
                                    fill_quick(layout, from, ranges, data, false, QUICK_ALONE);
                                }
                                _ => {
                                    fill_quick(layout, from, ranges, data, true, QUICK_ALONE);
                                }
                            }
                            fine_add(fine::TOTAL, nanos(t.elapsed()));
                            fine_add(fine::TAKES, 1);
                        }
                        let ms = began.elapsed().as_secs_f64() * 1e3;
                        best = best.min(ms);
                        all += ms;
                    }
                    let mean = all / FRAMES as f64;
                    let f: [f64; fine::COUNT] = std::array::from_fn(|i| FINE[i].swap(0, Ordering::Relaxed) as f64 / FRAMES as f64);
                    println!(
                        "{:<12} {:<9}: {mean:.2} ms a frame (best {best:.2}), {:.1} GB/s; lists {:.2} ms, {:.1} spreads {:.2} ms in them, \
                         {:.2} before the first job, {:.2} after the last; jobs: copying {:.2} ms, pairs {:.2} ms ({:.0} mine, {:.0} helpers'); \
                         alone {:.2} ms, {:.1} with no helper",
                        way,
                        if contended { "contended" } else { "alone" },
                        (bytes + words * 8) as f64 / (mean / 1e3) / 1e9,
                        f[fine::PIECES] / 1e6,
                        f[fine::CALLS],
                        f[fine::WALL] / 1e6,
                        f[fine::BEFORE] / 1e6,
                        f[fine::AFTER] / 1e6,
                        f[fine::COPYING] / 1e6,
                        f[fine::PAIRING] / 1e6,
                        f[fine::MINE],
                        f[fine::HELPED],
                        f[fine::ALONE] / 1e6,
                        f[fine::INLINE],
                    );
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    /// A compiler that drops the embedded root signature must not silently
    /// turn submission-owned short uploads into missing writes.
    #[test]
    #[ignore = "requires a D3D12 adapter and a working helper-shader compiler"]
    fn scatter_updates_selected_words_and_keeps_the_rest() {
        let host = host().expect("a real D3D12 host is required");
        let pass = pass(host).expect("the submission-owned scatter shader must be available");
        let initial: [u32; 64] = std::array::from_fn(|i| 0x1234_0000 | i as u32);
        let updates = [(3usize, 0xdead_beefu32), (29, 0x0123_4567), (61, 0x89ab_cdef)];
        let mut expected = initial;
        for &(index, value) in &updates {
            expected[index] = value;
        }
        let (upload, data) = host.upload_buffer(296).expect("upload buffer");
        let output = host.uav_buffer(256).expect("scatter destination");
        let readback = host.read_back_buffer(256).expect("readback buffer");
        let commands = host.new_list().expect("command list");
        // SAFETY: all mappings and copies stay inside their owned buffers.
        // Every resource remains alive until the synchronous submission ends.
        let actual = unsafe {
            data.cast::<u32>().copy_from_nonoverlapping(initial.as_ptr(), initial.len());
            data.add(256).write_bytes(0, 40);
            for (i, &(index, value)) in updates.iter().enumerate() {
                let pair = data.add(272 + i * 8).cast::<u32>();
                pair.write((index * 4) as u32);
                pair.add(1).write(value);
            }
            commands.list.ResourceBarrier(&[transition(
                &output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            commands.list.CopyBufferRegion(&output, 0, &upload, 0, 256);
            commands.list.ResourceBarrier(&[transition(
                &output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            commands.list.SetComputeRootSignature(&pass.root);
            commands.list.SetPipelineState(&pass.pso);
            let constants = [16u32, updates.len() as u32];
            commands.list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
            commands.list.SetComputeRootShaderResourceView(1, upload.GetGPUVirtualAddress() + 256);
            commands.list.SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
            commands.list.Dispatch(1, 1, 1);
            commands.list.ResourceBarrier(&[transition(
                &output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            commands.list.CopyBufferRegion(&readback, 0, &output, 0, 256);
            commands.list.Close().expect("close scatter list");
            host.execute_sync_internal(&commands);
            let mut mapped = std::ptr::null_mut();
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 256 }), Some(&mut mapped))
                .expect("map completed readback");
            let words = *mapped.cast::<[u32; 64]>();
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            host.device.GetDeviceRemovedReason().expect("device remains healthy");
            words
        };
        assert_eq!(actual, expected, "changed words and untouched neighbors");
    }
}
