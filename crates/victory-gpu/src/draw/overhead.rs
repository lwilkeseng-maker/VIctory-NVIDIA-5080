//! What the host lists hold per title command beyond the title's own work
//! (diagnostics builds count it, a line every 5 s from `crate::census`):
//! the barriers recorded between two of the title's draws, dispatches or
//! indirect executions, by where they come from; the moves of title
//! textures between states at a draw, by the state moved to; the pipeline,
//! root signature, heaps and root arguments set; and the alias copies
//! (`crate::texture::alias`).
//!
//! What the card pays for them (the RTX 5080 alone, `cargo test -p
//! victory-gpu --profile diag --lib -- --ignored bare_command_cost
//! alias_copy --nocapture`, 2026-11-30): a barrier between two small draws
//! that moves a colour texture to shader read and back ~1.2 us, two such
//! textures the same in one call or in four; the depth texture moved
//! between write and read 0.02 us; another pipeline 0.7-2.9 us; another
//! pair of descriptor heaps 0.02 us; a second or third wait for every
//! earlier shader write with nothing between them nothing more; a 1706x960
//! alias copy 60-77 us through a buffer, 21-26 us straight (runs of the
//! same day; the card was shared with other work, so +-30 %). So what
//! costs is a barrier point (a command with one or more barriers before
//! it), not the number of barriers at that point, nor how many calls hold
//! them: the line counts the points by origin.
//!
//! Release builds keep the entry points and count nothing.

use crate::host::HostList;

/// Where barriers recorded into a host list come from.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) enum Origin {
    /// The title's barriers (transitions, aliasing), as the host has them.
    Title = 0,
    /// The title's waits for every earlier shader write: pipeline syncs,
    /// enhanced barriers, barriers on buffers (`crate::list`).
    TitleWait = 1,
    /// Ours: a title texture moved to the state a use needs
    /// (`crate::list::ensure_state`).
    Moves = 2,
    /// Ours: a depth texture's colour twin or the copies between the two
    /// (`HostList::settle`).
    Twins = 3,
    /// Ours: the buffer an alias copy goes through.
    Alias = 4,
    /// Ours: a texture cut from a block given its place (uploads).
    Uploads = 5,
}

#[cfg(feature = "diagnostics")]
const ORIGINS: [&str; 6] = ["the title's barriers", "the title's waits", "moves of title textures", "depth twins", "alias copies", "uploads"];

/// What is set on a host list for the title's commands.
#[derive(Clone, Copy)]
pub(crate) enum Set {
    Pipeline = 0,
    /// The same pipeline as the last one set in the list, set again (the
    /// list was cut, or work of ours set its own in between).
    PipelineAgain = 1,
    RootSignature = 2,
    RootSignatureAgain = 3,
    Heaps = 4,
    HeapsAgain = 5,
    /// Root constant calls and their words.
    Constants = 6,
    ConstantWords = 7,
    /// Root views and one-view tables of ours.
    Views = 8,
    Tables = 9,
    /// A draw that only tests a depth texture with a colour twin
    /// (`VICTORY_TWIN_TESTED` leaves the twin as it was).
    TestedTwin = 10,
    /// State the host list held already, left out (`VICTORY_ROOT_ARGS_ONCE`
    /// and its siblings in `crate::draw`).
    Left = 11,
}

#[cfg(feature = "diagnostics")]
mod count {
    use std::sync::atomic::AtomicU64;

    pub(super) const ORIGINS: usize = 6;
    /// Title commands recorded; of them, with barriers before them: any,
    /// ours (any of origins 2 to 5), ours alone; then by origin.
    pub(super) static COMMANDS: [AtomicU64; 4 + ORIGINS] = [const { AtomicU64::new(0) }; 4 + ORIGINS];
    /// Barrier calls and their entries, by origin.
    pub(super) static CALLS: [AtomicU64; ORIGINS] = [const { AtomicU64::new(0) }; ORIGINS];
    pub(super) static ENTRIES: [AtomicU64; ORIGINS] = [const { AtomicU64::new(0) }; ORIGINS];
    /// Moves of title textures by the state moved to (render target, depth
    /// write, depth read, shader read, unordered access, copy destination,
    /// copy source, other); from one read state to another; back to the
    /// state the texture had before its last move in the list.
    pub(super) static MOVES: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    pub(super) static SETS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
    /// Alias copies: all, the first in their list, again after the list
    /// used the source otherwise, straight (`VICTORY_ALIAS_DIRECT`), bytes.
    pub(super) static ALIAS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    thread_local! {
        /// The host list barriers were last recorded into on this thread
        /// since its last command, and their origins (a bit each).
        pub(super) static PENDING: std::cell::Cell<(usize, u32)> = const { std::cell::Cell::new((0, 0)) };
        /// By host list and texture: the state before its last move.
        pub(super) static BEFORE: std::cell::RefCell<std::collections::HashMap<(usize, usize), u32>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
}

/// `entries` barriers of origin `from` were recorded into `list` in one call.
#[inline]
pub(crate) fn barrier(list: &HostList, from: Origin, entries: usize) {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        if entries == 0 {
            return;
        }
        count::CALLS[from as usize].fetch_add(1, Relaxed);
        count::ENTRIES[from as usize].fetch_add(entries as u64, Relaxed);
        let key = std::ptr::from_ref(list) as usize;
        count::PENDING.with(|p| {
            let (at, bits) = p.get();
            let kept = if at == key { bits } else { 0 };
            p.set((key, kept | 1 << (from as u32)));
        });
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (list, from, entries);
}

/// Title texture `resource` was moved in `list` from host state `before`
/// to `after` (`crate::list::ensure_state`), in a call of its own.
#[inline]
pub(crate) fn moved(list: &HostList, resource: usize, before: u32, after: u32) {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        barrier(list, Origin::Moves, 1);
        const READ: u32 = 0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000;
        let to = match after {
            0x4 => 0,
            0x10 => 1,
            a if a & 0x20 != 0 => 2,
            a if a & 0xc0 != 0 && a & !0xc0 == 0 => 3,
            0x8 => 4,
            0x400 => 5,
            0x800 => 6,
            _ => 7,
        };
        count::MOVES[to].fetch_add(1, Relaxed);
        if before != 0 && after != 0 && before & !READ == 0 && after & !READ == 0 {
            count::MOVES[8].fetch_add(1, Relaxed);
        }
        let key = (std::ptr::from_ref(list) as usize, resource);
        count::BEFORE.with(|b| {
            let mut b = b.borrow_mut();
            if b.len() > 16_384 {
                b.clear();
            }
            if b.insert(key, before) == Some(after) {
                count::MOVES[9].fetch_add(1, Relaxed);
            }
        });
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (list, resource, before, after);
}

/// A title command (draw, mesh dispatch, dispatch, indirect execution) was
/// recorded into `list`: whatever barriers came since the last one are its.
#[inline]
pub(crate) fn command(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let key = std::ptr::from_ref(list) as usize;
        let bits = count::PENDING.with(|p| {
            let (at, bits) = p.replace((0, 0));
            if at == key { bits } else { 0 }
        });
        count::COMMANDS[0].fetch_add(1, Relaxed);
        if bits == 0 {
            return;
        }
        let ours = bits & !0b11;
        count::COMMANDS[1].fetch_add(1, Relaxed);
        count::COMMANDS[2].fetch_add(u64::from(ours != 0), Relaxed);
        count::COMMANDS[3].fetch_add(u64::from(ours == bits), Relaxed);
        for origin in 0..count::ORIGINS {
            if bits & 1 << origin != 0 {
                count::COMMANDS[4 + origin].fetch_add(1, Relaxed);
            }
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = list;
}

/// `n` of `what` set on a host list.
#[inline]
pub(crate) fn set(what: Set, n: u64) {
    #[cfg(feature = "diagnostics")]
    count::SETS[what as usize].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}

/// An alias copy of `bytes` was recorded: the first in its list or again,
/// straight or through a buffer.
#[inline]
pub(crate) fn alias_copy(first: bool, straight: bool, bytes: u64) {
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let a = &count::ALIAS;
        a[0].fetch_add(1, Relaxed);
        a[if first { 1 } else { 2 }].fetch_add(1, Relaxed);
        a[3].fetch_add(u64::from(straight), Relaxed);
        a[4].fetch_add(bytes, Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (first, straight, bytes);
}

/// The line, per frame of the last `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let take = |a: &[std::sync::atomic::AtomicU64]| a.iter().map(|n| n.swap(0, Relaxed) as f64 / frames).collect::<Vec<_>>();
    let (commands, calls, entries, moves, sets, alias) = (
        take(&count::COMMANDS),
        take(&count::CALLS),
        take(&count::ENTRIES),
        take(&count::MOVES),
        take(&count::SETS),
        take(&count::ALIAS),
    );
    if commands[0] == 0.0 {
        return;
    }
    let origins: Vec<String> = ORIGINS
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{name} {:.0} ({:.0} calls, {:.0} barriers)", commands[4 + i], calls[i], entries[i]))
        .collect();
    tracing::info!(
        "draw overhead per frame: {:.0} title commands, {:.0} with barriers before them ({:.0} with ours, {:.0} with ours alone); \
         by origin, commands with them: {}; moves of title textures to render target {:.0}, depth write {:.0}, depth read {:.0}, \
         shader read {:.0}, unordered access {:.0}, copy destination {:.0}, copy source {:.0}, other {:.0}; of them from one \
         read state to another {:.0}, back to the state before the last move {:.0}; set: pipelines {:.0} ({:.0} the same \
         again), root signatures {:.0} ({:.0} again), heaps {:.0} ({:.0} again), root constants {:.0} ({:.0} words), root \
         views {:.0}, one-view tables {:.0}; left out as the list held them {:.0}; draws that only test a depth texture with a twin {:.0} (VICTORY_TWIN_TESTED: \
         now {}); alias copies {:.1} ({:.1} the first in their list, {:.1} again; {:.1} straight, VICTORY_ALIAS_DIRECT now \
         {}), {:.1} MB",
        commands[0],
        commands[1],
        commands[2],
        commands[3],
        origins.join(", "),
        moves[0],
        moves[1],
        moves[2],
        moves[3],
        moves[4],
        moves[5],
        moves[6],
        moves[7],
        moves[8],
        moves[9],
        sets[0],
        sets[1],
        sets[2],
        sets[3],
        sets[4],
        sets[5],
        sets[6],
        sets[7],
        sets[8],
        sets[9],
        sets[11],
        sets[10],
        if super::twin_tested() { "on" } else { "off" },
        alias[0],
        alias[1],
        alias[2],
        alias[3],
        if crate::texture::alias_direct() { "on" } else { "off" },
        alias[4] / f64::from(1 << 20),
    );
}
