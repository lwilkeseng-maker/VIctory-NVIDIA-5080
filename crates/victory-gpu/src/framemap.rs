//! The frame map (`VICTORY_FRAME_MAP=1`, off by default): what the title's
//! frame is made of, written down by looking at its lists, one file every so
//! many frames beside the log (never in the repository).
//!
//! Why: the card's time for the title's lists (38 ms indoors, 48-50 outdoors)
//! goes with the state changes between its commands, not with the commands
//! (run 108: ~4,600 pipeline sets and ~8,500 table sets for ~9,400 commands a
//! frame). Which of those changes lie in passes whose draws may change places
//! (depth only, opaque with depth written) was not known: the logs count by
//! list and by command, not by pass. Here each list is cut into passes at the
//! calls that bind render targets, and of each pass is kept: its targets, its
//! draws and dispatches by kind of command, its pipelines by kind
//! (`crate::pipeline::OrderKind`: depth only, opaque, opaque after a depth
//! pass, blended, over the screen, compute), how often the pipeline and the
//! tables changed between commands, and what a sort of neighbours
//! (`crate::list::thin`'s `sort`, `VICTORY_SORT_OPAQUE`) makes or would make
//! of the pipeline sets. Shaders are named as the log names them (stage and
//! hash; `victory translate --list` has the archive's names by hash).
//!
//! `VICTORY_FRAME_MAP=<n>`: every n frames (1: every 600); at most
//! [`FILES`] files a run. `VICTORY_FRAME_MAP_DIR=<folder>`: where (else the
//! folder of `VICTORY_LOG_FILE`, else the temporary folder). Needs
//! `VICTORY_THIN=1` (the launchers' default): the map is made where the
//! written-down calls are translated, by those threads.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use crate::pipeline::OrderKind;

const KINDS: usize = OrderKind::COUNT;
/// Files written in a run at most.
const FILES: u64 = 40;
/// Pipelines named in a pass.
const NAMED: usize = 8;

/// Every how many frames a map is written (0: never).
pub(crate) fn every() -> u64 {
    static ON: OnceLock<u64> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_FRAME_MAP").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        None | Some(0) => 0,
        Some(1) => 600,
        Some(n) => n.max(2),
    })
}

/// Whether a list begun now is looked at: the frame mapped next, or the one
/// before it (a list may be submitted a frame after it was begun).
pub(crate) fn wanted() -> bool {
    let every = every();
    every != 0 && WRITTEN.load(Relaxed) < FILES && {
        let frame = crate::frame::current();
        frame.is_multiple_of(every) || (frame + 1).is_multiple_of(every)
    }
}

static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// The commands a pass counts beside its draws.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Other {
    Dispatch = 0,
    IndirectDispatch = 1,
    Clear = 2,
    Copy = 3,
    Barrier = 4,
    Wait = 5,
    Rest = 6,
}
const OTHERS: usize = 7;

/// What a sort of neighbours did or would do in a stretch of draws: draws,
/// then pipeline sets and table sets, each as the title has them and sorted.
pub(crate) type Stretch = [u32; 5];

/// A pass: the commands of a list between two calls that bind targets.
#[derive(Default)]
struct Pass {
    bound: bool,
    targets: Vec<String>,
    depth: Option<String>,
    /// Direct, indexed, mesh, indirect.
    draws: [u32; 4],
    others: [u32; OTHERS],
    /// Draws and dispatches by kind of pipeline, and those of them before
    /// which the pipeline changed.
    by_kind: [u32; KINDS],
    changes: [u32; KINDS],
    tables: u32,
    /// Draws that may change places with their neighbours.
    free: u32,
    last: usize,
    /// By pipeline: commands, kind, group.
    pipelines: HashMap<usize, (u32, u8, u8)>,
    stretches: u32,
    sorted: Stretch,
    named: Vec<String>,
    distinct: u32,
}

impl Pass {
    fn commands(&self) -> u32 {
        self.by_kind.iter().sum()
    }

    fn command(&mut self, pipeline: usize, kind: u8, group: u8) {
        let k = (kind as usize).min(KINDS - 1);
        self.by_kind[k] += 1;
        if pipeline != self.last {
            self.changes[k] += 1;
            self.last = pipeline;
        }
        self.pipelines.entry(pipeline).or_insert((0, kind, group)).0 += 1;
    }

    /// What most of its commands are.
    fn class(&self) -> &'static str {
        let draws: u32 = self.draws.iter().sum();
        let Some((k, &n)) = self.by_kind.iter().enumerate().max_by_key(|&(_, &n)| n) else {
            return "nothing";
        };
        if n == 0 {
            return "no draws (copies, clears, barriers)";
        }
        match k {
            1 => "compute",
            2 if draws > 0 => "depth only (depth pass or shadow)",
            3 => "opaque, depth written (G-buffer or forward opaque)",
            4 => "opaque after a depth pass (depth equal)",
            5 => "opaque, depth tested and not written",
            6 => "over the screen (no depth)",
            7 => "blended (transparent, decals, effects)",
            _ => "unknown (shaders not translated yet)",
        }
    }
}

/// A list's map: its passes in order.
#[derive(Default)]
pub(crate) struct ListMap {
    passes: Vec<Pass>,
    compute: bool,
}

impl ListMap {
    pub(crate) fn new(compute: bool) -> Box<Self> {
        Box::new(ListMap { passes: vec![Pass::default()], compute })
    }

    fn pass(&mut self) -> &mut Pass {
        if self.passes.is_empty() {
            self.passes.push(Pass::default());
        }
        let last = self.passes.len() - 1;
        &mut self.passes[last]
    }

    /// The pass ends: its pipelines are named now, while they live.
    fn close(&mut self, text: &dyn Fn(usize) -> String) {
        let pass = self.pass();
        let mut most: Vec<(usize, (u32, u8, u8))> = pass.pipelines.drain().collect();
        pass.distinct = most.len() as u32;
        most.sort_by_key(|&(p, (n, ..))| (std::cmp::Reverse(n), p));
        pass.named = most
            .iter()
            .take(NAMED)
            .map(|&(p, (n, kind, group))| {
                let kind = OrderKind::NAMES[(kind as usize).min(KINDS - 1)];
                let free = match group {
                    0 => "",
                    1 => ", may change places (less)",
                    2 => ", may change places (greater)",
                    _ => ", may change places at level 2 (equal)",
                };
                format!("{n} x {kind}{free}: {}", text(p))
            })
            .collect();
    }

    /// Targets are bound: another pass begins (`colours`, `depth` as the
    /// title's views name them, described by the caller).
    pub(crate) fn targets(&mut self, colours: Vec<String>, depth: Option<String>, text: &dyn Fn(usize) -> String) {
        let last = self.pass().last;
        if self.pass().commands() == 0 && self.pass().others.iter().all(|&n| n == 0) {
            self.passes.pop();
        } else {
            self.close(text);
        }
        self.passes.push(Pass { bound: true, targets: colours, depth, last, ..Pass::default() });
    }

    /// A draw (`what`: direct, indexed, mesh, indirect) with `pipeline`, of
    /// `kind` and `group` (`crate::pipeline::Order`); `free`: it may change
    /// places; `tables`: table and view sets that changed something since the
    /// command before.
    pub(crate) fn draw(&mut self, what: usize, pipeline: usize, kind: u8, group: u8, free: bool, tables: u32) {
        let pass = self.pass();
        pass.draws[what.min(3)] += 1;
        pass.tables += tables;
        pass.free += u32::from(free);
        pass.command(pipeline, kind, group);
    }

    pub(crate) fn other(&mut self, what: Other, pipeline: usize) {
        let pass = self.pass();
        pass.others[what as usize] += 1;
        if matches!(what, Other::Dispatch | Other::IndirectDispatch) {
            pass.command(pipeline, OrderKind::Compute as u8, 0);
        }
    }

    /// A stretch of draws that may change places ended.
    pub(crate) fn stretch(&mut self, s: Stretch) {
        let pass = self.pass();
        pass.stretches += 1;
        for (a, b) in pass.sorted.iter_mut().zip(s) {
            *a += b;
        }
    }

    pub(crate) fn finish(&mut self, text: &dyn Fn(usize) -> String) {
        self.close(text);
    }
}

/// A texture a view names, for the map.
#[cfg(not(test))]
pub(crate) fn texture(resource: usize) -> String {
    if resource == 0 {
        return "none".into();
    }
    match crate::resource::texture_kind(resource as crate::object::This) {
        Some((w, h, format)) => format!("{resource:#x} {w}x{h} format {format}"),
        None => format!("{resource:#x}"),
    }
}

/// What was submitted in the frame being mapped, in order; each with what a
/// list's map is taken from once it is translated.
type Taken = Box<dyn FnOnce() -> Option<Box<ListMap>> + Send>;
static FRAME: Mutex<(u64, Vec<Taken>)> = Mutex::new((0, Vec::new()));

/// Lists were submitted, in this order; `take` waits for one's translation
/// and gives its map (none if it was not looked at).
pub(crate) fn submitted<T: Send + Sync + 'static>(lists: &[Arc<T>], take: fn(&T) -> Option<Box<ListMap>>) {
    let every = every();
    if every == 0 {
        return;
    }
    let frame = crate::frame::current();
    let mut held = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    if !held.1.is_empty() && held.0 != frame {
        let (of, lists) = (held.0, std::mem::take(&mut held.1));
        let n = WRITTEN.fetch_add(1, Relaxed);
        let spawned = std::thread::Builder::new().name("victory-frame-map".into()).spawn(move || {
            let maps: Vec<Option<Box<ListMap>>> = lists.into_iter().map(|take| take()).collect();
            write(of, n, &maps);
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread to write the frame map");
        }
    }
    if frame != 0 && frame.is_multiple_of(every) && WRITTEN.load(Relaxed) < FILES && held.1.len() < 4096 {
        held.0 = frame;
        for list in lists {
            let list = list.clone();
            held.1.push(Box::new(move || take(&list)));
        }
    }
}

fn folder() -> std::path::PathBuf {
    let asked = std::env::var_os("VICTORY_FRAME_MAP_DIR").map(std::path::PathBuf::from).or_else(|| {
        let log = std::path::PathBuf::from(std::env::var_os("VICTORY_LOG_FILE")?);
        Some(log.parent()?.to_path_buf())
    });
    // Never into a source tree (the map names the title's shaders).
    let in_tree = |dir: &std::path::Path| {
        std::fs::canonicalize(dir)
            .unwrap_or_else(|_| dir.to_path_buf())
            .ancestors()
            .any(|a| a.join("xtask").is_dir() && a.join("Cargo.toml").is_file())
    };
    match asked {
        Some(dir) if !dir.as_os_str().is_empty() && !in_tree(&dir) => dir,
        _ => std::env::temp_dir(),
    }
}

fn write(frame: u64, number: u64, maps: &[Option<Box<ListMap>>]) {
    let text = render(frame, maps);
    let path = folder().join(format!("frame-map-{}-{frame}.txt", std::process::id()));
    match std::fs::write(&path, text) {
        Ok(()) => tracing::info!(
            path = %path.display(),
            lists = maps.len(),
            "frame map written ({} of at most {FILES}; VICTORY_FRAME_MAP)",
            number + 1
        ),
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "the frame map was not written"),
    }
}

/// The map of a frame as text.
fn render(frame: u64, maps: &[Option<Box<ListMap>>]) -> String {
    let mut by_kind = [0u32; KINDS];
    let mut changes = [0u32; KINDS];
    let (mut stretches, mut sorted, mut tables, mut free) = (0u32, Stretch::default(), 0u32, 0u32);
    // Pipeline changes in passes by what most of the pass is.
    let mut by_class: Vec<(&'static str, [u32; 4])> = Vec::new();
    for pass in maps.iter().flatten().flat_map(|m| &m.passes) {
        for k in 0..KINDS {
            by_kind[k] += pass.by_kind[k];
            changes[k] += pass.changes[k];
        }
        stretches += pass.stretches;
        tables += pass.tables;
        free += pass.free;
        for (a, b) in sorted.iter_mut().zip(pass.sorted) {
            *a += b;
        }
        let class = pass.class();
        let at = by_class.iter().position(|(c, _)| *c == class).unwrap_or_else(|| {
            by_class.push((class, [0; 4]));
            by_class.len() - 1
        });
        let sums = &mut by_class[at].1;
        sums[0] += 1;
        sums[1] += pass.commands();
        sums[2] += pass.changes.iter().sum::<u32>();
        sums[3] += pass.sorted[1] - pass.sorted[2];
    }
    let all: u32 = changes.iter().sum();
    let mut t = String::new();
    let _ = writeln!(
        t,
        "frame map of frame {frame}: {} lists submitted ({} not looked at), {} draws and dispatches, {all} pipeline changes between them, {tables} table and view sets",
        maps.len(),
        maps.iter().filter(|m| m.is_none()).count(),
        by_kind.iter().sum::<u32>()
    );
    let _ = writeln!(t, "by kind of pipeline: commands, and commands before which the pipeline changed");
    for k in 0..KINDS {
        if by_kind[k] != 0 {
            let _ = writeln!(
                t,
                "  {:14} {:6} commands, {:6} pipeline changes ({:.0} % of all)",
                OrderKind::NAMES[k],
                by_kind[k],
                changes[k],
                100.0 * f64::from(changes[k]) / f64::from(all.max(1))
            );
        }
    }
    let _ = writeln!(t, "by what most of a pass is: passes, commands, pipeline changes, of them a sort takes away");
    by_class.sort_by_key(|&(_, s)| std::cmp::Reverse(s[2]));
    for (class, s) in &by_class {
        let _ = writeln!(t, "  {:6} passes {:6} commands {:6} changes {:6} away: {class}", s[0], s[1], s[2], s[3]);
    }
    let _ = writeln!(
        t,
        "draws that may change places with their neighbours (VICTORY_SORT_OPAQUE's rules): {free}, {} of them in {stretches} stretches of two and more; pipeline sets there {} as the title has them, {} sorted; table and view sets {} and {}",
        sorted[0], sorted[1], sorted[2], sorted[3], sorted[4]
    );
    for (i, map) in maps.iter().enumerate() {
        let Some(map) = map else {
            let _ = writeln!(t, "list {i}: not looked at (begun before the frame, or not written down)");
            continue;
        };
        let _ = writeln!(t, "list {i}{}: {} passes", if map.compute { " (compute)" } else { "" }, map.passes.len());
        for (n, pass) in map.passes.iter().enumerate() {
            let targets = if pass.bound {
                format!(
                    "targets [{}] depth {}",
                    pass.targets.join(", "),
                    pass.depth.as_deref().unwrap_or("none")
                )
            } else {
                "no targets bound in this list yet".into()
            };
            let _ = writeln!(t, "  pass {n}: {}; {targets}", pass.class());
            let o = &pass.others;
            let _ = writeln!(
                t,
                "    draws {} (direct {}, indexed {}, mesh {}, indirect {}), dispatches {} + {} indirect, clears {}, copies {}, barriers {}, waits and writes {}, other {}",
                pass.draws.iter().sum::<u32>(),
                pass.draws[0],
                pass.draws[1],
                pass.draws[2],
                pass.draws[3],
                o[0],
                o[1],
                o[2],
                o[3],
                o[4],
                o[5],
                o[6]
            );
            if pass.commands() == 0 {
                continue;
            }
            let kinds: Vec<String> = (0..KINDS)
                .filter(|&k| pass.by_kind[k] != 0)
                .map(|k| format!("{} {} ({} changes)", OrderKind::NAMES[k], pass.by_kind[k], pass.changes[k]))
                .collect();
            let _ = writeln!(
                t,
                "    pipelines: {} distinct, {} changes; {}; table and view sets {}",
                pass.distinct,
                pass.changes.iter().sum::<u32>(),
                kinds.join(", "),
                pass.tables
            );
            if pass.free != 0 {
                let s = pass.sorted;
                let _ = writeln!(
                    t,
                    "    may change places: {} draws, {} in {} stretches; pipeline sets {} -> {} sorted, table and view sets {} -> {}",
                    pass.free, s[0], pass.stretches, s[1], s[2], s[3], s[4]
                );
            }
            for name in &pass.named {
                let _ = writeln!(t, "      {name}");
            }
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_cut_into_passes_at_its_targets_and_counted_by_kind() {
        let text = |p: usize| format!("pipeline {p}");
        let mut map = ListMap::new(false);
        map.other(Other::Dispatch, 9);
        map.targets(vec![], Some("depth".into()), &text);
        for p in [1, 2, 1, 2] {
            map.draw(3, p, OrderKind::DepthOnly as u8, 2, true, 1);
        }
        map.stretch([4, 4, 2, 4, 4]);
        map.targets(vec!["colour".into()], None, &text);
        map.draw(0, 5, OrderKind::Blended as u8, 0, false, 0);
        map.finish(&text);
        assert_eq!(map.passes.len(), 3);
        assert_eq!(map.passes[0].class(), "compute");
        assert_eq!(map.passes[1].class(), "depth only (depth pass or shadow)");
        // The first draw's pipeline is another one than the dispatch's.
        assert_eq!(map.passes[1].changes[OrderKind::DepthOnly as usize], 4);
        assert_eq!(map.passes[1].distinct, 2);
        assert_eq!(map.passes[2].class(), "blended (transparent, decals, effects)");
        let t = render(600, &[Some(map), None]);
        assert!(t.contains("2 lists submitted (1 not looked at), 6 draws and dispatches, 6 pipeline changes"), "{t}");
        assert!(t.contains("pipeline sets 4 -> 2 sorted"), "{t}");
        assert!(t.contains("2 x depth-only, may change places (greater): pipeline 1"), "{t}");
        assert!(t.contains("list 1: not looked at"), "{t}");
    }
}
