//! The process's RAM by pool, said in the log every ten seconds in every
//! build: the line `RAM by pool:`.
//!
//! `crate::procmem` says what the address space holds by kind (a walk every
//! five seconds); `copystat`'s memory lines (diagnostics builds) say much more,
//! but not in the release builds people play. This line puts the pools the
//! layer makes next to the process's figures, from counters the pools keep
//! anyway, so that a cut can be checked in a game of any build:
//!
//! - the process: its working set (pages of mapped views count once per
//!   view, so the title's page pool seen through our views of it counts more
//!   than once there), its private working set (RAM no other view or process
//!   shares), its private bytes (commit), and the RAM budget
//!   (`VICTORY_RAM_BUDGET_MB`, `crate::residency::ram_budget`);
//! - host copies of title memory (`crate::shadow`): the windows of memory
//!   outside buffers by where their bytes are, and the title memory they lie
//!   over (each byte once: what they hold beyond it is overlap, copied once
//!   per window); the stretches that hold overlapping windows once
//!   (`VICTORY_WINDOW_SHARE_MB`, `crate::winshare`), and with that switch
//!   the ranges shaders wrote in such windows (what the sharing assumes not
//!   to happen); title buffers' copies; the snapshot buffers kept for reuse
//!   and those let go idle (`VICTORY_SNAPSHOT_IDLE_S`);
//! - the pools of blocks (`crate::pool`), texture staging, host lists and
//!   their scratch, the shaders kept;
//! - the largest regions at host addresses the last `procmem` walk found,
//!   each with what of it is in memory (one page a MiB asked) and the file
//!   it maps, if any: a view of a section of the pagefile says none.
//!
//! With `VICTORY_HEAP_SITES` a second line, `our heap:`, follows it: our own
//! allocations alive by size, and the places that hold and make most
//! (`crate::heapsites`).
//!
//! What it costs: a thread of its own that wakes every ten seconds; the
//! windows' walk takes their map's reading lock (some hundreds of entries),
//! the pools' blocks take each pool's lock for a moment; no work on any
//! frame's thread. `VICTORY_RAM_LINE=0` leaves it out.

use std::sync::atomic::Ordering::Relaxed;

/// How often the line comes.
const EVERY: std::time::Duration = std::time::Duration::from_secs(10);
/// One page asked about stands for this much of a region.
const STEP: usize = 1 << 20;

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAM_LINE").is_none_or(|v| v != "0"))
}

/// Starts the line's thread the first time (called with the frame-rate
/// line's five-second part); it says the line every ten seconds from then on.
pub(crate) fn line() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    crate::heapsites::start();
    if !on() {
        return;
    }
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ram-line".into()).spawn(|| {
            loop {
                std::thread::sleep(EVERY);
                log();
            }
        });
    });
}

/// The process's memory: working set, private working set, private bytes.
pub(crate) fn process() -> [u64; 3] {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX2};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS_EX2 { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure (the call reads `cb`).
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } == 0 {
        return [0; 3];
    }
    [c.WorkingSetSize as u64, c.PrivateWorkingSetSize as u64, c.PrivateUsage as u64]
}

/// Of the region `[base, base + size)`, the bytes in the process's memory,
/// one page asked a [`STEP`].
fn in_memory(base: usize, size: u64) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let size = size as usize;
    let mut asked: Vec<[usize; 2]> = (0..size.div_ceil(STEP)).map(|i| [base + i * STEP, 0]).collect();
    let mut present = 0u64;
    for chunk in asked.chunks_mut(4096) {
        // SAFETY: our own process; the chunk holds that many entries of two
        // words each, as the call fills them in.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), chunk.as_mut_ptr().cast(), (chunk.len() * 16) as u32) } != 0;
        if ok {
            present += chunk.iter().filter(|a| a[1] & 1 != 0).count() as u64;
        }
    }
    (present * STEP as u64).min(size as u64)
}

/// The file a view at `at` maps, its last part; `None` for a view of a
/// section of the pagefile (or what is no view).
fn mapped_file(at: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 512];
    // SAFETY: our own process; the buffer's length in characters.
    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), at as *const _, name.as_mut_ptr(), name.len() as u32) } as usize;
    if n == 0 {
        return None;
    }
    let full = String::from_utf16_lossy(&name[..n.min(name.len())]);
    Some(short_name(&full).to_owned())
}

/// The last two parts of a path (a folder and a file), enough to tell whose
/// a file is without the user's folders in the log.
fn short_name(full: &str) -> &str {
    let mut parts = full.rmatch_indices('\\');
    match (parts.next(), parts.next()) {
        (Some(_), Some((at, _))) => &full[at + 1..],
        (Some((at, _)), None) => &full[at + 1..],
        _ => full,
    }
}

fn log() {
    let mb = |b: u64| b >> 20;
    let [working, private_working, private] = process();
    let (free, _) = crate::procmem::system_memory();
    let budget = match crate::residency::ram_budget() {
        Some(b) => format!("; budget {} MB (VICTORY_RAM_BUDGET_MB), over it: {}", mb(b), crate::residency::over_budget()),
        None => String::new(),
    };
    let [live, live_bytes, card_sides, card_twins, by_address_card, by_address_pc, pageable] = crate::shadow::copy_ram();
    let w = crate::shadow::window_ram();
    let [cold, cold_pages, cold_back, cold_sweeps] = crate::shadow::cold_ram();
    let cold = if crate::shadow::cold_sides().is_some() {
        format!(
            ", of those CPU sides given back while cold (VICTORY_COLD_SIDES) {} MB now, {cold_pages} pages given back and {cold_back} taken back in {cold_sweeps} sweeps",
            mb(cold)
        )
    } else {
        String::new()
    };
    let [heaps, heap_bytes, placed, placed_bytes, missed] = crate::winshare::counts();
    let [texture_blocks, staging_blocks, upload_blocks, shared_blocks] = crate::pool::ram();
    let staging = crate::texture::live_staging_bytes();
    let alive = |i: usize| crate::host::ALIVE[i].load(Relaxed);
    let (idle_lists, idle_scratch, lists_trimmed) = crate::list::idle_now();
    let [shaders, shader_bytes, translated, translated_bytes, library, _, _] = crate::pipeline::kept();
    #[cfg(feature = "diagnostics")]
    let own = {
        let [bytes, blocks] = crate::copystat::own_total();
        format!("; our own allocations {} MB in {blocks} blocks", mb(bytes))
    };
    #[cfg(not(feature = "diagnostics"))]
    let own = match crate::heapsites::alive() {
        Some([bytes, blocks]) => format!("; our own allocations {} MB in {blocks} blocks", mb(bytes)),
        None => String::new(),
    };
    let [snapshots, snapshot_bytes, snapshots_gone, snapshot_bytes_gone, snapshot_idle] = crate::shadow::snapshot_ram();
    let snapshots = format!(
        "; snapshot buffers kept {snapshots} {} MB, {snapshots_gone} let go idle so far {} MB ({})",
        mb(snapshot_bytes),
        mb(snapshot_bytes_gone),
        if snapshot_idle == 0 {
            "kept for good, VICTORY_SNAPSHOT_IDLE_S=0".to_owned()
        } else {
            format!("after {snapshot_idle} s, VICTORY_SNAPSHOT_IDLE_S")
        },
    );
    let [reads, read_bytes, reads_gone, read_bytes_gone] = crate::texture::read_ram();
    let [slimmed, slimmed_bytes] = crate::host::lists_slimmed();
    let snapshots = format!(
        "{snapshots}; big texture reads' buffers kept {reads} {} MB, {reads_gone} let go idle so far {} MB (after {} s, \
         VICTORY_IDLE_POOL_S); lists slimmed at a reset so far {slimmed}, about {} MB given back (VICTORY_LISTS_SLIM)",
        mb(read_bytes),
        mb(read_bytes_gone),
        crate::idlepool::idle_seconds(),
        mb(slimmed_bytes),
    );
    let (code_drops, [code_gone, code_gone_bytes, code_again, code_again_bytes, code_failed]) = crate::pipeline::code_ram();
    let code = if code_drops {
        format!(
            " (VICTORY_DXIL_DROP: {code_gone} let go idle so far {} MB, {code_again} read again {} MB, {code_failed} not read)",
            mb(code_gone_bytes),
            mb(code_again_bytes)
        )
    } else {
        String::new()
    };
    let [shared_written, shared_written_bytes] = crate::winshare::written_so_far();
    let shared_written = if crate::winshare::set() != 0 {
        format!(
            "; ranges shaders wrote in windows of live stretches so far {shared_written} {} MB (0: the sharing's risk not met)",
            mb(shared_written_bytes)
        )
    } else {
        String::new()
    };
    let biggest: Vec<String> = crate::procmem::LAST_BIGGEST
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .into_iter()
        .map(|(at, bytes, kind)| {
            let file = if kind == crate::procmem::Kind::Mapped {
                match mapped_file(at) {
                    Some(file) => format!(", file {file}"),
                    None => ", a section of the pagefile".to_owned(),
                }
            } else {
                String::new()
            };
            format!(
                "{at:#x} {} MB {} ({} MB in memory{file})",
                mb(bytes),
                if kind == crate::procmem::Kind::Private { "private" } else { "mapped" },
                mb(in_memory(at, bytes)),
            )
        })
        .collect();
    tracing::info!(
        "RAM by pool: the process {} MB in memory, {} MB of it private, {} MB private bytes; the PC has {} MB free{budget} \
         | host copies of title memory {live} {} MB; windows outside buffers {} MB over {} MB of title memory: in the PC's \
         memory alone {} {} MB, with a side in the card's memory {} {} MB (their CPU sides as much in the PC's), in card \
         memory the CPU maps {} {} MB; stretches holding overlapping windows once (VICTORY_WINDOW_SHARE_MB) {heaps} {} MB \
         with {placed} windows {} MB in them ({missed} did not fit{shared_written}); title buffers' sides in the card's memory {} MB (their \
         CPU sides as much in the PC's, {} MB of them pageable{cold}), their hash twins {} MB; memory by address {} MB on the \
         card, {} MB in the PC's{snapshots} | blocks: textures {texture_blocks} MB (the card's), staging {staging_blocks} MB and \
         uploads {upload_blocks} MB (write-combined), shared {shared_blocks} MB (cached); texture staging alive {} MB \
         | host lists {}, {idle_lists} idle keeping {} MB, {lists_trimmed} idle ones let go so far; their scratch {} \
         chunks {} MB ({} spare {} MB), other upload buffers {} {} MB | shader containers {shaders} {} MB, translations \
         {translated} {} MB{code}, the pipeline library's file {} MB{own} | largest at host addresses: {}",
        mb(working),
        mb(private_working),
        mb(private),
        mb(free),
        mb(live_bytes),
        mb(w[7]),
        mb(w[6]),
        w[4],
        mb(w[5]),
        w[2],
        mb(w[3]),
        w[0],
        mb(w[1]),
        mb(heap_bytes),
        mb(placed_bytes),
        mb(card_sides),
        mb(pageable),
        mb(card_twins),
        mb(by_address_card),
        mb(by_address_pc),
        mb(staging),
        alive(0),
        mb(idle_scratch),
        alive(1),
        mb(alive(2)),
        alive(3),
        mb(alive(4)),
        alive(6),
        mb(alive(7)),
        mb(shader_bytes),
        mb(translated_bytes),
        mb(library),
        if biggest.is_empty() { "not walked yet (VICTORY_PROCESS_MEMORY)".to_owned() } else { biggest.join(", ") },
    );
    // Whose our own heap's blocks are (`VICTORY_HEAP_SITES`).
    if let Some(line) = crate::heapsites::line() {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_cut_to_its_folder_and_file() {
        assert_eq!(short_name(r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\abc.toc"), r"DXCache\abc.toc");
        assert_eq!(short_name(r"\file.bin"), "file.bin");
        assert_eq!(short_name("file.bin"), "file.bin");
    }

    /// What this process has in memory of a region it just wrote.
    #[test]
    fn the_pages_of_a_written_region_are_found_in_memory() {
        let mut v = vec![1u8; 8 << 20];
        v[0] = 2;
        let at = v.as_ptr() as usize;
        assert!(in_memory(at.next_multiple_of(STEP), 4 << 20) >= 3 << 20);
        assert!(process()[0] > 0);
        assert!(mapped_file(at).is_none());
    }
}
