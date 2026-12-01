//! Draws that may change places are put in the order of their pipelines
//! before they are translated (`VICTORY_SORT_OPAQUE=1`, off by default;
//! `VICTORY_AB=<s>,VICTORY_SORT_OPAQUE` turns it on and off list by list).
//!
//! Why: the card's time for the title's lists goes with the state changes
//! between its commands (~4,600 pipeline sets and ~8,500 table sets for
//! ~9,400 commands a frame; a draw after a pipeline and binding change costs
//! the card 3-6 us, an empty one 0.05), and the title's order is the
//! console's, made for its hardware contexts. Depth-tested opaque draws that
//! write depth give the same picture in any order: each pixel ends with the
//! nearest fragment. So within a stretch of such draws the stream of calls is
//! written anew, the draws of one pipeline together (pipelines in the order
//! they first came, then draws of one binding together, then as they came),
//! each with the state it had. A stretch whose sorted order would not have
//! fewer pipeline, table and view sets than the title's is left as it is.
//!
//! This is done on the written-down calls, before they are translated, by the
//! threads that translate: a stream the title could have written itself, so
//! all that the translation does for a draw (binds, barriers, the indirect
//! work) follows the new order by itself.
//!
//! What a stretch is, each condition needed:
//! - draws only (direct, indexed, mesh, indirect draws): any other call that
//!   does something ends it: targets, clears, copies, barriers, dispatches,
//!   waits, writes, heaps, compute root arguments, our own work, the close;
//! - every draw's pipeline is of one group (`crate::pipeline::Order`): depth
//!   test less/less-equal and depth written, or greater/greater-equal and
//!   written (level 1), or, with `VICTORY_SORT_OPAQUE=2`, depth equal and not
//!   written; no blending, logic operation, alpha to coverage or stencil
//!   write; no shader of it stores to buffers or textures; its shaders are
//!   translated (else nothing is known of them);
//! - every draw's pipeline writes the same colour (the same write mask for
//!   each target): a nearer draw that writes depth alone, drawn first, hides
//!   the colour a farther draw writes when it is drawn first;
//! - a depth view is bound (a writable one for the groups that write);
//! - the state of every draw is known here as `crate::draw::State` would hold
//!   it: the pipeline, the graphics root arguments (table, view or constants
//!   per slot, constants by value), vertex and index buffers, topology,
//!   viewports, scissors, blend factor, stencil reference, depth bounds and
//!   sample mask. A call this model cannot follow (a root slot or constant
//!   beyond its room) makes it pass the rest of the list on as it is.
//!
//! What may differ: where two draws of different pipelines put fragments at
//! exactly the same depth on a pixel (coplanar faces: Z-fighting, or a layer
//! drawn over its base with less-equal), the one drawn later (earlier, under
//! a strict test) wins, and that may now be the other one. Pipelines keep the
//! order in which they first came in the stretch, which keeps "base, then its
//! layer" where the layer has a pipeline of its own. And the title's order
//! may have been front to back: a sorted stretch may shade more pixels that
//! are covered later.
//!
//! A root argument a draw never set (unknown here) is left as the draw
//! emitted before it has it: a draw whose pipeline reads an argument the
//! title never set is wrong already.
//!
//! `VICTORY_SORT_WINDOW=<n>` (512): draws held at most; a stretch longer than
//! that is sorted in pieces, so that translation is not held back for long
//! behind the title's recording.

use super::*;
use std::collections::HashMap;

use crate::framemap::{ListMap, Other};

/// 0: off; 1: stretches of draws that write depth; 2: also those that test
/// for an equal depth.
pub(super) fn level() -> u8 {
    static ASKED: OnceLock<u8> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| match std::env::var("VICTORY_SORT_OPAQUE").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    });
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_SORT_OPAQUE") {
        return if on { asked.max(1) } else { 0 };
    }
    asked
}

fn window() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_SORT_WINDOW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512usize).clamp(2, 65536)
    })
}

/// Since the last line of the log: stretches of two draws and more, their
/// draws, draws that changed their place, pipeline sets as the title has
/// them and sorted, table and view sets likewise; draws that may change
/// places at all; stretches ended by the window; lists passed on unsorted
/// from some call on; stretches left as they are (sorted they would not
/// have fewer sets).
static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    // (Counted for the frame map alone, in its frames, they say nothing
    // per frame.)
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    let changes = crate::ab::bit("VICTORY_SORT_OPAQUE").is_some();
    #[cfg(not(any(feature = "diagnostics", feature = "ab")))]
    let changes = false;
    if level() == 0 && !changes {
        return;
    }
    tracing::info!(
        "draws that may change places per frame (VICTORY_SORT_OPAQUE={}): {:.0}, {:.0} of them in {:.1} stretches of two and more ({:.1} ended by the window of {}, {:.1} left as they are: no fewer sets sorted), {:.0} changed places; pipeline sets there {:.0} as the title has them, {:.0} sorted; table and view sets {:.0} and {:.0}; {:.2} lists passed on as they are from a call the model cannot follow",
        level(),
        c[7],
        c[1],
        c[0],
        c[8],
        window(),
        c[10],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[9]
    );
}

/// What is known of a pipeline: `crate::pipeline::Order`'s group and kind.
#[derive(Clone, Copy, Default)]
pub(super) struct Info {
    pub(super) group: u8,
    pub(super) kind: u8,
    pub(super) writes: u32,
}

/// What the sorter asks about the title's objects (the tests answer for
/// objects of their own).
pub(super) trait Look {
    fn pipeline(&self, pipeline: u64) -> Info;
    /// Whether the signature's executions are draws (`None`: not known).
    fn indirect_draws(&self, signature: u64) -> Option<bool>;
    /// For the frame map.
    fn pipeline_text(&self, pipeline: u64) -> String;
    fn texture_text(&self, resource: u64) -> String;
}

/// The title's objects.
#[cfg(not(test))]
pub(super) struct Real;

#[cfg(not(test))]
impl Look for Real {
    fn pipeline(&self, pipeline: u64) -> Info {
        let order = crate::pipeline::order(pipeline as This);
        let bakes = order.group != 0 && crate::draw::bake_pipeline(pipeline as This);
        Info { group: if bakes { 0 } else { order.group }, kind: order.kind as u8, writes: order.writes }
    }
    fn indirect_draws(&self, signature: u64) -> Option<bool> {
        match crate::signature::layout(signature as This)?.1 {
            [[0 | 1 | 10, ..]] => Some(true),
            [[2 | 105, ..]] => Some(false),
            _ => None,
        }
    }
    fn pipeline_text(&self, pipeline: u64) -> String {
        crate::pipeline::order_text(pipeline as This)
    }
    fn texture_text(&self, resource: u64) -> String {
        crate::framemap::texture(resource as usize)
    }
}

/// Root slots and constants of a slot the model has room for.
const ROOTS: usize = 32;
const CONSTANTS: usize = 256;
const BUFFERS: usize = 32;
const _: () = assert!(size_of::<VertexView>() == 16 && size_of::<IndexView>() == 16);

/// The state of a draw, a key each: its value is where in the arena the call
/// that sets it begins, plus one (0: never set in this list).
const K_PIPELINE: usize = 0;
const K_TOPOLOGY: usize = 1;
const K_STENCIL: usize = 2;
const K_BOUNDS: usize = 3;
const K_MASK: usize = 4;
const K_VIEWPORTS: usize = 5;
const K_SCISSORS: usize = 6;
const K_BLEND: usize = 7;
const K_INDEX: usize = 8;
const K_ROOT: usize = 9;
const K_BUFFER: usize = K_ROOT + ROOTS;
const KEYS: usize = K_BUFFER + BUFFERS;

const fn head(op: u64, len: usize) -> u64 {
    op | (len as u64) << 16
}

fn mix(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95)
}

/// A draw held back.
struct Unit {
    /// Its call in the arena.
    at: u32,
    pipeline: u64,
    /// Of its tables, views and buffers.
    binding: u64,
}

/// The state of one list's stream as it goes by, and the draws held back.
pub(super) struct Sorter {
    /// 0: nothing is sorted (the stretches are counted for the frame map).
    level: u8,
    window: usize,
    /// The rest of the list is passed on as it is.
    blind: bool,
    /// Calls that set state (the values of the keys) and the draws held back.
    arena: Vec<u64>,
    /// The state as the title has it now, and as the translation has it.
    now: [u32; KEYS],
    sent: [u32; KEYS],
    /// The pipeline now, and the hash of the tables, views and buffers.
    pipeline: u64,
    binding: u64,
    /// Table and view sets that changed something since the last command.
    table_sets: u32,
    /// The draws held back, the state of each ([`KEYS`] words), their group.
    units: Vec<Unit>,
    states: Vec<u32>,
    group: (u8, u32),
    /// Whether targets were bound in this list, a depth view among them, a
    /// writable one.
    depth: Option<bool>,
    order: Vec<(u32, u32, u32)>,
    ranks: HashMap<u64, u32>,
    values: Vec<u32>,
    pub(super) map: Option<Box<ListMap>>,
    counts: [u64; 11],
}

impl Sorter {
    pub(super) fn new(level: u8, map: Option<Box<ListMap>>) -> Box<Self> {
        Box::new(Sorter {
            level,
            window: window(),
            blind: false,
            arena: Vec::new(),
            now: [0; KEYS],
            sent: [0; KEYS],
            pipeline: 0,
            binding: 0,
            table_sets: 0,
            units: Vec::new(),
            states: Vec::new(),
            group: (0, 0),
            depth: None,
            order: Vec::new(),
            ranks: HashMap::new(),
            values: Vec::new(),
            map,
            counts: [0; 11],
        })
    }

    /// For another list.
    pub(super) fn renew(&mut self, level: u8, map: Option<Box<ListMap>>) {
        self.level = level;
        self.map = map;
        self.blind = false;
        self.units.clear();
        self.states.clear();
        self.forget();
        self.counts = [0; 11];
    }

    /// Whether the stream [`Self::feed`] writes is the one to translate.
    pub(super) fn live(&self) -> bool {
        self.level != 0
    }

    /// A list begins: nothing is set.
    fn forget(&mut self) {
        self.arena.clear();
        self.now = [0; KEYS];
        self.sent = [0; KEYS];
        self.pipeline = 0;
        self.binding = 0;
        self.table_sets = 0;
        self.depth = None;
        self.group = (0, 0);
    }

    /// The list is translated: its counts go to the line, its map is ended.
    pub(super) fn end(&mut self, look: &impl Look) -> Option<Box<ListMap>> {
        for (total, n) in COUNTS.iter().zip(std::mem::take(&mut self.counts)) {
            if n != 0 {
                total.fetch_add(n, Relaxed);
            }
        }
        let mut map = self.map.take()?;
        map.finish(&|p| look.pipeline_text(p as u64));
        Some(map)
    }

    /// The words of the call at `at` (a key's value), without its head.
    fn call(&self, at: u32) -> &[u64] {
        let at = at as usize - 1;
        &self.arena[at + 1..at + 1 + (self.arena[at] >> 16) as usize]
    }

    fn whole(&self, at: u32) -> &[u64] {
        let at = at as usize - 1;
        &self.arena[at..at + 1 + (self.arena[at] >> 16) as usize]
    }

    /// Whether two values of a key set the same.
    fn same(&self, a: u32, b: u32) -> bool {
        a == b || a != 0 && b != 0 && self.whole(a) == self.whole(b)
    }

    /// Sets `key` to the call `words` (head first): whether that changed it.
    fn set(&mut self, key: usize, words: &[u64]) -> bool {
        let was = self.now[key];
        if was != 0 && self.whole(was) == words {
            return false;
        }
        self.now[key] = self.arena.len() as u32 + 1;
        self.arena.extend_from_slice(words);
        true
    }

    /// A table or view is set at root `slot`.
    fn root(&mut self, slot: u64, words: &[u64]) {
        if slot as usize >= ROOTS {
            self.blind = true;
            return;
        }
        let key = K_ROOT + slot as usize;
        let was = self.bound(key);
        if self.set(key, words) {
            self.binding ^= was ^ self.bound(key);
            self.table_sets += 1;
        }
    }

    /// What `key` adds to the hash of the binding (constants: nothing).
    fn bound(&self, key: usize) -> u64 {
        let at = self.now[key];
        if at == 0 || self.arena[at as usize - 1] & 0xffff == GRAPHICS_CONSTANTS {
            return 0;
        }
        self.whole(at).iter().fold(key as u64 + 1, |h, &w| mix(h, w))
    }

    /// Constants are set at root `slot` from `offset` on.
    fn constants(&mut self, slot: u64, offset: u64, values: impl ExactSizeIterator<Item = u32>) {
        let end = offset as usize + values.len();
        if slot as usize >= ROOTS || end > CONSTANTS {
            self.blind = true;
            return;
        }
        let key = K_ROOT + slot as usize;
        let was = self.now[key];
        let mut held = std::mem::take(&mut self.values);
        held.clear();
        let constants = was != 0 && self.arena[was as usize - 1] & 0xffff == GRAPHICS_CONSTANTS;
        if constants {
            let w = self.call(was);
            held.extend((0..w[1] as usize).map(|i| (w[2 + i / 2] >> (32 * (i % 2))) as u32));
        }
        let mut changed = !constants || held.len() < end;
        if held.len() < end {
            held.resize(end, 0);
        }
        for (place, value) in held[offset as usize..end].iter_mut().zip(values) {
            changed |= *place != value;
            *place = value;
        }
        if changed {
            // A table or view there before is gone from the binding.
            self.binding ^= self.bound(key);
            self.now[key] = self.arena.len() as u32 + 1;
            self.arena.push(head(GRAPHICS_CONSTANTS, 2 + held.len().div_ceil(2)));
            self.arena.push(slot);
            self.arena.push(held.len() as u64);
            for pair in held.chunks(2) {
                self.arena.push(u64::from(pair[0]) | u64::from(pair.get(1).copied().unwrap_or(0)) << 32);
            }
        }
        self.values = held;
    }

    /// Vertex buffers are set or cleared from `start` on.
    fn buffers(&mut self, w: &[u64]) {
        let (start, count) = (w[0] as u32 as usize, (w[0] >> 32) as usize);
        let given = w.get(1).copied().unwrap_or(0) != 0;
        if given && w.len() < 2 + 2 * count {
            self.blind = true;
            return;
        }
        for i in 0..count.min(BUFFERS.saturating_sub(start)) {
            let slot = (start + i) as u64 | 1 << 32;
            let key = K_BUFFER + start + i;
            let was = self.bound(key);
            let changed = if given {
                self.set(key, &[head(VERTEX_BUFFERS, 4), slot, 1, w[2 + 2 * i], w[3 + 2 * i]])
            } else {
                self.set(key, &[head(VERTEX_BUFFERS, 2), slot, 0])
            };
            if changed {
                self.binding ^= was ^ self.bound(key);
            }
        }
    }

    /// Runs `stream` (whole calls of one list, in order) through. Sorting
    /// ([`Self::live`]): `out` gets the stream to translate in its place.
    /// Else nothing is written and `stream` is the one to translate.
    pub(super) fn feed(&mut self, stream: &[u64], out: &mut Vec<u64>, look: &impl Look) {
        const P: fn(Plain) -> u64 = |p| p as u64;
        let mut i = 0;
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let Some(whole) = stream.get(i..i + 1 + len) else {
                // (Never: streams hold whole calls.)
                self.barrier(out);
                self.blind = true;
                self.pass(&stream[i..], out);
                return;
            };
            let w = &whole[1..];
            i += 1 + len;
            if op == RESET {
                self.barrier(out);
                self.pass(whole, out);
                self.blind = false;
                self.forget();
                // The translation's state begins with the pipeline named.
                let pipeline = w.first().copied().unwrap_or(0);
                self.set(K_PIPELINE, &[head(P(Plain::SET_PIPELINE), 1), pipeline]);
                self.sent[K_PIPELINE] = self.now[K_PIPELINE];
                self.pipeline = pipeline;
                continue;
            }
            if op == UPLOAD {
                // Memory the list keeps: where in the stream does not matter.
                self.pass(whole, out);
                continue;
            }
            if self.blind {
                self.pass(whole, out);
                continue;
            }
            // Calls that set what a draw is made with.
            let key = match op {
                n if n == P(Plain::TOPOLOGY) => Some(K_TOPOLOGY),
                n if n == P(Plain::STENCIL_REF) => Some(K_STENCIL),
                n if n == P(Plain::DEPTH_BOUNDS) => Some(K_BOUNDS),
                n if n == P(Plain::SAMPLE_MASK) => Some(K_MASK),
                VIEWPORTS => Some(K_VIEWPORTS),
                SCISSORS => Some(K_SCISSORS),
                BLEND_FACTOR => Some(K_BLEND),
                _ => None,
            };
            if let Some(key) = key {
                self.set(key, whole);
                continue;
            }
            match op {
                // (A call of another shape than these are written with is
                // one the model cannot follow.)
                n if n == P(Plain::SET_PIPELINE) => {
                    if len == 1 {
                        self.set(K_PIPELINE, whole);
                        self.pipeline = w[0];
                    } else {
                        self.blind = true;
                    }
                }
                n if n == P(Plain::GRAPHICS_TABLE) || n == P(Plain::GRAPHICS_VIEW) => {
                    if len == 2 {
                        self.root(w[0] & 0xffff_ffff, whole);
                    } else {
                        self.blind = true;
                    }
                }
                n if n == P(Plain::GRAPHICS_CONSTANT) => {
                    if len == 3 {
                        self.constants(w[0] & 0xffff_ffff, w[2] & 0xffff_ffff, std::iter::once(w[1] as u32));
                    } else {
                        self.blind = true;
                    }
                }
                GRAPHICS_CONSTANTS => {
                    if len >= 2 && w[1] <= CONSTANTS as u64 && (w[1] as usize).div_ceil(2) <= len - 2 {
                        let values = (0..w[1] as usize).map(|i| (w[2 + i / 2] >> (32 * (i % 2))) as u32);
                        self.constants(w[0] & 0xffff_ffff, w[0] >> 32, values);
                    } else {
                        self.blind = true;
                    }
                }
                INDEX_BUFFER => {
                    let was = self.bound(K_INDEX);
                    if self.set(K_INDEX, whole) {
                        self.binding ^= was ^ self.bound(K_INDEX);
                    }
                }
                VERTEX_BUFFERS => {
                    if len >= 2 {
                        self.buffers(w);
                    } else {
                        self.blind = true;
                    }
                }
                _ => {
                    self.command(op, whole, out, look);
                    continue;
                }
            }
            if self.blind {
                // The call just now is one the model cannot follow: what is
                // held goes out with the state before it, then the call.
                self.counts[9] += 1;
                self.barrier(out);
                self.pass(whole, out);
            }
        }
    }

    /// A call that does something: a draw is held back if it may change
    /// places; anything else goes out after all that is held.
    fn command(&mut self, op: u64, whole: &[u64], out: &mut Vec<u64>, look: &impl Look) {
        const P: fn(Plain) -> u64 = |p| p as u64;
        let w = &whole[1..];
        let draw = match op {
            n if n == P(Plain::DRAW) => Some(0),
            n if n == P(Plain::DRAW_INDEXED) => Some(1),
            n if n == P(Plain::DISPATCH_MESH) => Some(2),
            // (With arguments in the card's memory it is dropped.)
            n if n == P(Plain::DISPATCH_MESH_X) && w.get(2) == Some(&0) => Some(2),
            n if n == P(Plain::EXECUTE_INDIRECT) => match look.indirect_draws(w.first().copied().unwrap_or(0)) {
                Some(true) => Some(3),
                _ => None,
            },
            _ => None,
        };
        if let Some(what) = draw {
            let info = look.pipeline(self.pipeline);
            let level = if self.level == 0 { 1 } else { self.level };
            let free = match (info.group, self.depth) {
                (1 | 2, Some(true)) => true,
                (3, Some(_)) => level >= 2,
                _ => false,
            };
            if let Some(map) = &mut self.map {
                map.draw(what, self.pipeline as usize, info.kind, info.group, free, self.table_sets);
            }
            self.table_sets = 0;
            if !free {
                self.barrier(out);
                self.pass(whole, out);
                return;
            }
            self.counts[7] += 1;
            if !self.units.is_empty() && self.group != (info.group, info.writes) {
                self.flush(out);
            }
            self.group = (info.group, info.writes);
            self.units.push(Unit { at: self.arena.len() as u32, pipeline: self.pipeline, binding: self.binding });
            self.arena.extend_from_slice(whole);
            self.states.extend_from_slice(&self.now);
            if self.units.len() >= self.window {
                self.counts[8] += 1;
                self.flush(out);
            }
            return;
        }
        self.barrier(out);
        self.pass(whole, out);
        if op == TARGETS && w.len() >= 3 {
            let n = (w[0] as usize).min(8);
            // The depth view's record: tag and whether described, the
            // resource, then the description (format, dimension; flags).
            let record = |k: usize| w.get(3 + k * RECORD..3 + (k + 1) * RECORD);
            let depth = if w[2] != 0 { record(n) } else { None };
            const READ_ONLY_DEPTH: u64 = 1;
            self.depth = depth.map(|d| d[0] >> 32 == 0 || d[3] & READ_ONLY_DEPTH == 0);
            if let Some(map) = &mut self.map {
                let colours = (0..n)
                    .map(|k| match record(k) {
                        Some(r) if w[1] >> k & 1 != 0 => look.texture_text(r[1]),
                        _ => "none".into(),
                    })
                    .collect();
                let depth = depth.map(|d| {
                    let writable = if d[0] >> 32 == 0 || d[3] & READ_ONLY_DEPTH == 0 { "written" } else { "read only" };
                    format!("{} ({writable})", look.texture_text(d[1]))
                });
                map.targets(colours, depth, &|p| look.pipeline_text(p as u64));
            }
            return;
        }
        if let Some(map) = &mut self.map {
            let what = match op {
                n if n == P(Plain::DISPATCH) || n == P(Plain::DISPATCH_X) => Other::Dispatch,
                n if n == P(Plain::EXECUTE_INDIRECT) => Other::IndirectDispatch,
                CLEAR_RTV | CLEAR_DSV => Other::Clear,
                COPY_TEXTURE => Other::Copy,
                n if n == P(Plain::COPY_BUFFER)
                    || n == P(Plain::COPY_RESOURCE)
                    || n == P(Plain::COPY_RESOURCE_X)
                    || n == P(Plain::COPY_MEMORY)
                    || n == P(Plain::RESOLVE) =>
                {
                    Other::Copy
                }
                BARRIER | BARRIER_GROUPS => Other::Barrier,
                n if n == P(Plain::WRITE32)
                    || n == P(Plain::WRITE64)
                    || n == P(Plain::WAIT_VALUE)
                    || n == P(Plain::WAIT_VALUE64)
                    || n == P(Plain::SYNC) =>
                {
                    Other::Wait
                }
                CLOSE | HEAPS | COMPUTE_CONSTANTS => return,
                n if n <= P(Plain::COMPUTE_VIEW) => return,
                _ => Other::Rest,
            };
            if matches!(what, Other::Dispatch | Other::IndirectDispatch) {
                self.table_sets = 0;
            }
            map.other(what, self.pipeline as usize);
        }
    }

    fn pass(&self, words: &[u64], out: &mut Vec<u64>) {
        if self.live() {
            out.extend_from_slice(words);
        }
    }

    /// All that is held goes out, and then the state as the title has it:
    /// what comes next finds the translation where the title is.
    pub(super) fn barrier(&mut self, out: &mut Vec<u64>) {
        self.flush(out);
        for key in 0..KEYS {
            let now = self.now[key];
            if now != 0 && !self.same(now, self.sent[key]) {
                self.pass(self.whole(now), out);
            }
            if now != 0 {
                self.sent[key] = now;
            }
        }
    }

    /// Pipeline sets, and table and view sets, that bring the state `from`
    /// to `to`; `from` becomes `to` where `to` is set.
    fn step(&self, from: &mut [u32; KEYS], to: &[u32], out: Option<&mut Vec<u64>>) -> (u32, u32) {
        let (mut pipelines, mut tables) = (0, 0);
        let mut out = out;
        for key in 0..KEYS {
            let (a, b) = (from[key], to[key]);
            if b == 0 || a == b {
                continue;
            }
            from[key] = b;
            if a != 0 && self.whole(a) == self.whole(b) {
                continue;
            }
            if key == K_PIPELINE {
                pipelines += 1;
            } else if (K_ROOT..K_BUFFER).contains(&key) && self.arena[b as usize - 1] & 0xffff != GRAPHICS_CONSTANTS {
                tables += 1;
            }
            if let Some(out) = out.as_deref_mut() {
                out.extend_from_slice(self.whole(b));
            }
        }
        (pipelines, tables)
    }

    /// The draws held go out, sorted, each with its state.
    pub(super) fn flush(&mut self, out: &mut Vec<u64>) {
        let n = self.units.len();
        if n == 0 {
            return;
        }
        let state = |i: usize| &self.states[i * KEYS..(i + 1) * KEYS];
        // As the title has them.
        let mut before = (0, 0);
        if n >= 2 {
            let mut from = self.sent;
            for i in 0..n {
                let (p, t) = self.step(&mut from, state(i), None);
                before = (before.0 + p, before.1 + t);
            }
        }
        let mut order = std::mem::take(&mut self.order);
        let mut ranks = std::mem::take(&mut self.ranks);
        order.clear();
        ranks.clear();
        for (i, unit) in self.units.iter().enumerate() {
            let next = ranks.len() as u32;
            let pipeline = *ranks.entry(unit.pipeline).or_insert(next);
            let next = ranks.len() as u32;
            let binding = *ranks.entry(mix(unit.pipeline ^ 0x9e37_79b9_7f4a_7c15, unit.binding)).or_insert(next);
            order.push((pipeline, binding, i as u32));
        }
        order.sort_unstable();
        // What the sorted order costs; it is taken only if that is less
        // (the title's order may keep tables together that this one parts).
        let mut after = (0, 0);
        if n >= 2 {
            let mut from = self.sent;
            for &(.., i) in &order {
                let (p, t) = self.step(&mut from, state(i as usize), None);
                after = (after.0 + p, after.1 + t);
            }
        }
        let kept = n >= 2 && after.0 + after.1 >= before.0 + before.1;
        if kept {
            after = before;
        }
        let mut moved = 0;
        if self.live() {
            let mut sent = self.sent;
            for place in 0..n {
                let i = if kept { place } else { order[place].2 as usize };
                moved += u64::from(place != i);
                self.step(&mut sent, state(i), Some(&mut *out));
                let at = self.units[i].at as usize;
                out.extend_from_slice(&self.arena[at..at + 1 + (self.arena[at] >> 16) as usize]);
            }
            self.sent = sent;
        } else {
            // (Not sorting, the translation ends where the title is.)
            moved = if kept { 0 } else { order.iter().enumerate().filter(|&(place, &(.., i))| place != i as usize).count() as u64 };
            let last = state(n - 1);
            for key in 0..KEYS {
                if last[key] != 0 {
                    self.sent[key] = last[key];
                }
            }
        }
        if n >= 2 {
            self.counts[0] += 1;
            self.counts[1] += n as u64;
            self.counts[2] += moved;
            self.counts[3] += u64::from(before.0);
            self.counts[4] += u64::from(after.0);
            self.counts[5] += u64::from(before.1);
            self.counts[6] += u64::from(after.1);
            self.counts[10] += u64::from(kept);
            if let Some(map) = &mut self.map {
                map.stretch([n as u32, before.0, after.0, before.1, after.1]);
            }
        }
        self.order = order;
        self.ranks = ranks;
        self.units.clear();
        self.states.clear();
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Pipelines 1-99 write depth under a less test (50-59 no colour), 100-199
    /// under a greater one, 200-299 test for an equal depth, the others blend.
    pub(crate) struct Fake;
    impl Look for Fake {
        fn pipeline(&self, p: u64) -> Info {
            Info { group: [1, 2, 3, 0][(p as usize / 100).min(3)], kind: 3, writes: if (50..60).contains(&p) { 0 } else { 0xf } }
        }
        fn indirect_draws(&self, signature: u64) -> Option<bool> {
            Some(signature == 7)
        }
        fn pipeline_text(&self, p: u64) -> String {
            format!("pipeline {p}")
        }
        fn texture_text(&self, r: u64) -> String {
            format!("texture {r}")
        }
    }

    pub(crate) const P: fn(Plain) -> u64 = |p| p as u64;

    pub(crate) fn put(s: &mut Vec<u64>, op: u64, args: &[u64]) {
        s.push(head(op, args.len()));
        s.extend_from_slice(args);
    }

    /// Targets: `colours` views and a depth view (`read_only`: described so).
    pub(crate) fn targets(s: &mut Vec<u64>, colours: usize, depth: bool, read_only: bool) {
        let mut args = vec![colours as u64, (1 << colours) - 1, u64::from(depth)];
        for k in 0..=colours {
            let mut record = [0u64; RECORD];
            record[1] = 0x1000 + k as u64;
            if k == colours && read_only {
                record[0] = 1 << 32;
                record[3] = 1;
            }
            args.extend_from_slice(&record);
        }
        put(s, TARGETS, &args);
    }

    /// The state a stream leaves each draw with, as `crate::draw::State`
    /// keeps it: per draw, its words and all that was set.
    fn run(stream: &[u64]) -> Vec<(Vec<u64>, String)> {
        let mut roots: Vec<String> = vec![String::new(); 40];
        let mut constants: Vec<Option<Vec<u32>>> = vec![None; 40];
        let mut buffers = vec![[0u64; 2]; 32];
        let mut rest: std::collections::BTreeMap<u64, Vec<u64>> = Default::default();
        let mut draws = Vec::new();
        let mut i = 0;
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let w = &stream[i + 1..i + 1 + len];
            i += 1 + len;
            match op {
                n if n == P(Plain::GRAPHICS_TABLE) || n == P(Plain::GRAPHICS_VIEW) => {
                    roots[w[0] as usize] = format!("{n}:{}", w[1]);
                    constants[w[0] as usize] = None;
                }
                n if n == P(Plain::GRAPHICS_CONSTANT) => {
                    let c = constants[w[0] as usize].get_or_insert_with(Vec::new);
                    if c.len() <= w[2] as usize {
                        c.resize(w[2] as usize + 1, 0);
                    }
                    c[w[2] as usize] = w[1] as u32;
                    roots[w[0] as usize].clear();
                }
                GRAPHICS_CONSTANTS => {
                    let (slot, offset, count) = (w[0] as u32 as usize, (w[0] >> 32) as usize, w[1] as usize);
                    let c = constants[slot].get_or_insert_with(Vec::new);
                    if c.len() < offset + count {
                        c.resize(offset + count, 0);
                    }
                    for k in 0..count {
                        c[offset + k] = (w[2 + k / 2] >> (32 * (k % 2))) as u32;
                    }
                    roots[slot].clear();
                }
                VERTEX_BUFFERS => {
                    let (start, count) = (w[0] as u32 as usize, (w[0] >> 32) as usize);
                    for k in 0..count {
                        buffers[start + k] = if w[1] != 0 { [w[2 + 2 * k], w[3 + 2 * k]] } else { [0; 2] };
                    }
                }
                n if n == P(Plain::DRAW)
                    || n == P(Plain::DRAW_INDEXED)
                    || n == P(Plain::DISPATCH_MESH)
                    || n == P(Plain::EXECUTE_INDIRECT)
                    || n == P(Plain::DISPATCH)
                    || n == CLEAR_DSV =>
                {
                    draws.push((
                        stream[i - 1 - len..i].to_vec(),
                        format!("{roots:?} {constants:?} {buffers:?} {rest:?}"),
                    ));
                }
                RESET => {
                    rest.insert(P(Plain::SET_PIPELINE), w.to_vec());
                }
                TARGETS | CLOSE | UPLOAD => {}
                n => {
                    rest.insert(n, w.to_vec());
                }
            }
        }
        draws
    }

    /// A stream of `n` draws, their pipelines and tables coming round in
    /// turn, constants per draw, a clear in the middle.
    fn scene(n: u64, pipelines: &[u64]) -> Vec<u64> {
        let mut s = Vec::new();
        put(&mut s, RESET, &[pipelines[0]]);
        targets(&mut s, 1, true, false);
        put(&mut s, VIEWPORTS, &[1, 0, 0, 0]);
        put(&mut s, P(Plain::TOPOLOGY), &[4]);
        for i in 0..n {
            put(&mut s, P(Plain::SET_PIPELINE), &[pipelines[i as usize % pipelines.len()]]);
            put(&mut s, P(Plain::GRAPHICS_TABLE), &[1, 0x5000 + pipelines[i as usize % pipelines.len()] % 2]);
            if i % 5 == 0 {
                put(&mut s, P(Plain::GRAPHICS_VIEW), &[2, 0x9000 + i]);
            }
            put(&mut s, GRAPHICS_CONSTANTS, &[4 << 32, 3, i | (i * 7) << 32, 9]);
            if i % 4 == 1 {
                put(&mut s, P(Plain::GRAPHICS_CONSTANT), &[0, 77 + i, 1]);
            }
            if i % 6 == 0 {
                put(&mut s, VERTEX_BUFFERS, &[1 << 32 | (i % 2), 1, 0xa000 + i, 16]);
                put(&mut s, INDEX_BUFFER, &[1, 0xb000 + i, 2]);
            }
            if i == n / 2 {
                put(&mut s, CLEAR_DSV, &[0, 1, 0]);
            }
            match i % 3 {
                0 => put(&mut s, P(Plain::DRAW), &[3, 1, i, 0]),
                1 => put(&mut s, P(Plain::DRAW_INDEXED), &[3, 1, i, 0, 0]),
                _ => put(&mut s, P(Plain::EXECUTE_INDIRECT), &[7, 1, 0x40, i, 0, 0]),
            }
        }
        put(&mut s, P(Plain::DISPATCH), &[n, 1, 1]);
        put(&mut s, CLOSE, &[]);
        s
    }

    fn sorted(stream: &[u64], level: u8, pieces: usize) -> (Vec<u64>, [u64; 11]) {
        let mut sorter = Sorter::new(level, None);
        sorter.window = 4096;
        let mut out = Vec::new();
        // In pieces, cut at calls, as the streams are handed over.
        let mut cuts = vec![0];
        let mut i = 0;
        while i < stream.len() {
            i += 1 + (stream[i] >> 16) as usize;
            cuts.push(i);
        }
        let step = (cuts.len() / pieces).max(1);
        let mut from = 0;
        for cut in cuts.iter().skip(step).step_by(step).chain(std::iter::once(&stream.len())) {
            sorter.feed(&stream[from..*cut], &mut out, &Fake);
            from = *cut;
        }
        (out, sorter.counts)
    }

    #[test]
    fn every_draw_keeps_its_state_and_pipelines_come_together() {
        let stream = scene(60, &[1, 2, 3, 2, 1, 5]);
        for pieces in [1, 7] {
            let (out, counts) = sorted(&stream, 1, pieces);
            let (mut was, mut is) = (run(&stream), run(&out));
            assert_eq!(was.len(), 62);
            assert_ne!(was, is, "nothing changed places");
            // The clear and the dispatch stay where they are, with all before
            // them before them.
            let at = |draws: &[(Vec<u64>, String)], op: u64| draws.iter().position(|d| d.0[0] & 0xffff == op).unwrap();
            assert_eq!(at(&was, CLEAR_DSV), at(&is, CLEAR_DSV));
            assert_eq!(was.last(), is.last());
            let middle = at(&was, CLEAR_DSV);
            let mut first: Vec<_> = was[..middle].to_vec();
            let mut first_is: Vec<_> = is[..middle].to_vec();
            first.sort();
            first_is.sort();
            assert_eq!(first, first_is);
            was.sort();
            is.sort();
            assert_eq!(was, is, "a draw's state differs");
            // Two stretches of 30 draws: 29 pipeline sets each as they came
            // (the first draw's is set before the stretch), three when sorted.
            assert_eq!(counts[..2], [2, 60]);
            assert_eq!((counts[3], counts[4]), (58, 6));
            assert!(counts[4] + counts[6] < counts[3] + counts[5], "{counts:?}");
        }
    }

    #[test]
    fn draws_of_one_pipeline_and_draws_with_equal_keys_keep_their_order() {
        let stream = scene(40, &[1, 2]);
        let (out, _) = sorted(&stream, 1, 3);
        let firsts = |s: &[u64], pipeline: u64| -> Vec<u64> {
            let (mut now, mut found, mut i) = (0, Vec::new(), 0);
            while i < s.len() {
                let (op, len) = (s[i] & 0xffff, (s[i] >> 16) as usize);
                if op == P(Plain::SET_PIPELINE) || op == RESET {
                    now = s[i + 1];
                } else if now == pipeline && (op == P(Plain::DRAW) || op == P(Plain::DRAW_INDEXED)) {
                    found.push(s[i + 3]);
                }
                i += 1 + len;
            }
            found
        };
        // Tables come round in two, so within a pipeline the draws of one
        // table come together; among those the title's order holds.
        for p in [1, 2] {
            let (was, is) = (firsts(&stream, p), firsts(&out, p));
            assert_eq!(was.len(), is.len());
            let mut again = is.clone();
            again.sort();
            assert_eq!(was, again);
        }
    }

    #[test]
    fn what_may_not_change_places_stays() {
        // Blended pipelines, a read-only depth view, no depth view, draws
        // that test for an equal depth at level 1, and draws that write
        // colour among draws that write none.
        for (pipelines, depth, read_only, level) in [
            (vec![300u64, 301], true, false, 2u8),
            (vec![1, 50], true, false, 2),
            (vec![1, 2], true, true, 2),
            (vec![1, 2], false, false, 2),
            (vec![200, 201], true, false, 1),
        ] {
            let mut s = Vec::new();
            put(&mut s, RESET, &[0]);
            targets(&mut s, 1, depth, read_only);
            for i in 0..12u64 {
                put(&mut s, P(Plain::SET_PIPELINE), &[pipelines[i as usize % 2]]);
                put(&mut s, P(Plain::DRAW), &[3, 1, i, 0]);
            }
            put(&mut s, CLOSE, &[]);
            let (out, counts) = sorted(&s, level, 2);
            assert_eq!(run(&s), run(&out), "{pipelines:?}");
            assert_eq!(counts[0], 0);
        }
        // Equal-depth draws change places at level 2, also under a read-only
        // view; never with draws that write depth.
        let mut s = Vec::new();
        put(&mut s, RESET, &[0]);
        targets(&mut s, 1, true, false);
        for (i, p) in [1u64, 200, 2, 201, 1, 200, 201, 200].into_iter().enumerate() {
            put(&mut s, P(Plain::SET_PIPELINE), &[p]);
            put(&mut s, P(Plain::DRAW), &[3, 1, i as u64, 0]);
        }
        put(&mut s, CLOSE, &[]);
        let (out, counts) = sorted(&s, 2, 1);
        let order: Vec<u64> = run(&out).iter().map(|d| d.0[3]).collect();
        assert_eq!(order, [0, 1, 2, 3, 4, 5, 7, 6]);
        assert_eq!(counts[..3], [1, 3, 2]);
    }

    #[test]
    fn a_call_the_model_cannot_follow_passes_the_rest_on_and_nothing_is_lost() {
        let mut s = scene(20, &[1, 2, 3]);
        let close = s.len() - 1;
        s.truncate(close);
        put(&mut s, P(Plain::SET_PIPELINE), &[2]);
        put(&mut s, P(Plain::DRAW), &[3, 1, 100, 0]);
        put(&mut s, P(Plain::GRAPHICS_TABLE), &[39, 1]);
        for i in 0..6u64 {
            put(&mut s, P(Plain::SET_PIPELINE), &[1 + i % 2]);
            put(&mut s, P(Plain::DRAW), &[3, 1, 200 + i, 0]);
        }
        put(&mut s, CLOSE, &[]);
        let (out, counts) = sorted(&s, 1, 5);
        let (was, is) = (run(&s), run(&out));
        assert_eq!(was[was.len() - 6..], is[is.len() - 6..]);
        let (mut was, mut is) = (was, is);
        was.sort();
        is.sort();
        assert_eq!(was, is);
        assert_eq!(counts[9], 1);
        // Our own work and the list's memory are named once, where they were
        // among the calls that do something.
        let mut s = Vec::new();
        put(&mut s, RESET, &[1]);
        targets(&mut s, 0, true, false);
        put(&mut s, P(Plain::DRAW), &[3, 1, 0, 0]);
        put(&mut s, UPLOAD, &[0xdead]);
        put(&mut s, P(Plain::SET_PIPELINE), &[2]);
        put(&mut s, P(Plain::DRAW), &[3, 1, 1, 0]);
        put(&mut s, EXTERNAL, &[0xbeef]);
        put(&mut s, P(Plain::DRAW), &[3, 1, 2, 0]);
        put(&mut s, CLOSE, &[]);
        let (out, _) = sorted(&s, 1, 1);
        let ops = |s: &[u64]| {
            let (mut i, mut ops) = (0, Vec::new());
            while i < s.len() {
                ops.push(s[i] & 0xffff);
                i += 1 + (s[i] >> 16) as usize;
            }
            ops
        };
        let found = ops(&out);
        assert_eq!(found.iter().filter(|&&op| op == UPLOAD).count(), 1);
        assert_eq!(found.iter().filter(|&&op| op == EXTERNAL).count(), 1);
        let draws_before = found.iter().take_while(|&&op| op != EXTERNAL).filter(|&&op| op == P(Plain::DRAW)).count();
        assert_eq!(draws_before, 2);
        assert_eq!(found.last(), Some(&CLOSE));
    }

    #[test]
    fn counting_for_the_map_writes_nothing_and_counts_the_same() {
        let stream = scene(60, &[1, 2, 3, 2, 1, 5]);
        let (out, dry) = sorted(&stream, 0, 4);
        assert!(out.is_empty());
        let (_, live) = sorted(&stream, 1, 4);
        assert_eq!(dry, live);
        let mut sorter = Sorter::new(0, Some(ListMap::new(false)));
        sorter.feed(&stream, &mut Vec::new(), &Fake);
        assert!(sorter.end(&Fake).is_some());
    }

    /// Rectangles at depths of their own, drawn by four pipelines in turn
    /// (one leaves pixels out), each with its constants.
    const PICTURE: &str = r#"
#define ROOT "RootConstants(num32BitConstants=8, b0)"
cbuffer C : register(b0) { float4 rect; float4 look; };
[RootSignature(ROOT)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 corner = float2((id == 1 || id == 2 || id == 4) ? 1.0 : 0.0, (id == 2 || id == 4 || id == 5) ? 1.0 : 0.0);
    return float4(rect.xy + corner * rect.zw, look.x, 1.0);
}
[RootSignature(ROOT)]
float4 ps(float4 at : SV_Position) : SV_Target {
#if KIND == 0
    return float4(look.yzw, 1.0);
#elif KIND == 1
    return float4(look.wzy * 0.5, 0.75);
#elif KIND == 2
    if ((uint(at.x) + uint(at.y)) % 3 == 0) discard;
    return float4(look.zwy, 0.5);
#else
    return float4(1.0 - look.yzw, 0.25);
#endif
}
"#;

    /// The stream of the scene: `n` draws, pipelines 1-4 in no order.
    fn picture_stream(n: u32) -> Vec<u64> {
        let mut s = Vec::new();
        put(&mut s, RESET, &[1]);
        targets(&mut s, 1, true, false);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as u32
        };
        // Every draw a depth of its own: none ties with another.
        let mut depths: Vec<u32> = (1..=n).collect();
        for i in (1..depths.len()).rev() {
            depths.swap(i, next() as usize % (i + 1));
        }
        for depth in depths {
            let unit = |v: u32| (v % 1000) as f32 / 1000.0;
            put(&mut s, P(Plain::SET_PIPELINE), &[1 + u64::from(next() % 4)]);
            let values = [
                unit(next()) * 1.6 - 1.0,
                unit(next()) * 1.6 - 1.0,
                0.2 + unit(next()) * 0.6,
                0.2 + unit(next()) * 0.6,
                depth as f32 / (n + 1) as f32,
                unit(next()),
                unit(next()),
                unit(next()),
            ]
            .map(f32::to_bits);
            let words: Vec<u64> = values.chunks(2).map(|v| u64::from(v[0]) | u64::from(v[1]) << 32).collect();
            put(&mut s, GRAPHICS_CONSTANTS, &[&[0, 8][..], &words[..]].concat());
            put(&mut s, P(Plain::DRAW), &[6, 1, 0, 0]);
        }
        put(&mut s, CLOSE, &[]);
        s
    }

    #[test]
    fn the_picture_is_the_same_sorted_on_warp() {
        use crate::indirect::tests::WarpHarness;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        const SIDE: u32 = 64;
        let Some(mut gpu) = WarpHarness::new() else { return };
        let compile = |entry: &str, target: &str, kind: u32| {
            crate::hlsl::compile_for("sort test", &format!("#define KIND {kind}\n{PICTURE}"), entry, target)
                .expect("the test's shaders compile")
        };
        let vs = compile("vs", "vs_5_1", 0);
        // SAFETY: plain D3D12 on the test's device; every object lives until
        // the fence after its last use.
        unsafe {
            let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, &vs).unwrap();
            let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
            let pipelines: Vec<ID3D12PipelineState> = (0..4)
                .map(|kind| {
                    let ps = compile("ps", "ps_5_1", kind);
                    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        VS: code(&vs),
                        PS: code(&ps),
                        SampleMask: u32::MAX,
                        RasterizerState: D3D12_RASTERIZER_DESC {
                            FillMode: D3D12_FILL_MODE_SOLID,
                            CullMode: D3D12_CULL_MODE_NONE,
                            DepthClipEnable: true.into(),
                            ..Default::default()
                        },
                        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                            DepthEnable: true.into(),
                            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                            DepthFunc: if kind % 2 == 0 { D3D12_COMPARISON_FUNC_LESS } else { D3D12_COMPARISON_FUNC_LESS_EQUAL },
                            ..Default::default()
                        },
                        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                        NumRenderTargets: 1,
                        DSVFormat: DXGI_FORMAT_D32_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    };
                    desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
                    desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
                    gpu.device.CreateGraphicsPipelineState(&desc).unwrap()
                })
                .collect();
            let heap = |kind| -> ID3D12DescriptorHeap {
                gpu.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: 1, ..Default::default() })
                    .unwrap()
            };
            let (rtvs, dsvs) = (heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV), heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV));
            let (rtv, dsv) = (rtvs.GetCPUDescriptorHandleForHeapStart(), dsvs.GetCPUDescriptorHandleForHeapStart());
            let (readback, mapped, _) = gpu.shared_buffer(u64::from(SIDE * SIDE * 4));
            // The picture a stream of the scene makes.
            let mut draw = |stream: &[u64]| -> (Vec<u8>, u32) {
                let texture = |format, flags, state| {
                    let mut texture: Option<ID3D12Resource> = None;
                    gpu.device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                            D3D12_HEAP_FLAG_NONE,
                            &D3D12_RESOURCE_DESC {
                                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                                Width: u64::from(SIDE),
                                Height: SIDE,
                                DepthOrArraySize: 1,
                                MipLevels: 1,
                                Format: format,
                                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                                Flags: flags,
                                ..Default::default()
                            },
                            state,
                            None,
                            &mut texture,
                        )
                        .unwrap();
                    texture.unwrap()
                };
                let colour = texture(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                );
                let depth = texture(
                    DXGI_FORMAT_D32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
                gpu.device.CreateRenderTargetView(&colour, None, rtv);
                gpu.device.CreateDepthStencilView(&depth, None, dsv);
                let l = &gpu.list;
                l.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                l.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.0], None);
                l.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                l.SetGraphicsRootSignature(&root);
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l.RSSetViewports(&[D3D12_VIEWPORT {
                    Width: SIDE as f32,
                    Height: SIDE as f32,
                    MaxDepth: 1.0,
                    ..Default::default()
                }]);
                l.RSSetScissorRects(&[RECT { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
                let (mut i, mut sets) = (0, 0);
                while i < stream.len() {
                    let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
                    let w = &stream[i + 1..i + 1 + len];
                    i += 1 + len;
                    match op {
                        n if n == P(Plain::SET_PIPELINE) || n == RESET => {
                            sets += u32::from(n != RESET);
                            l.SetPipelineState(&pipelines[w[0] as usize - 1]);
                        }
                        GRAPHICS_CONSTANTS => l.SetGraphicsRoot32BitConstants(
                            w[0] as u32,
                            w[1] as u32,
                            w[2..].as_ptr().cast(),
                            (w[0] >> 32) as u32,
                        ),
                        n if n == P(Plain::DRAW) => l.DrawInstanced(w[0] as u32, w[1] as u32, w[2] as u32, w[3] as u32),
                        TARGETS | CLOSE => {}
                        other => panic!("a call the scene does not make: {other}"),
                    }
                }
                crate::barstat::rb(l, &[crate::host::transition(
                    &colour,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let destination = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: SIDE,
                                Height: SIDE,
                                Depth: 1,
                                RowPitch: SIDE * 4,
                            },
                        },
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&colour),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                l.CopyTextureRegion(&destination, 0, 0, 0, &source, None);
                gpu.submit_and_wait();
                (std::slice::from_raw_parts(mapped, (SIDE * SIDE * 4) as usize).to_vec(), sets)
            };
            let stream = picture_stream(240);
            let (out, counts) = sorted(&stream, 1, 9);
            let (was, sets_before) = draw(&stream);
            let (is, sets_after) = draw(&out);
            assert_eq!(counts[..2], [1, 240]);
            assert!(counts[2] > 100, "few draws changed places: {counts:?}");
            assert!(sets_before > 150 && sets_after <= 4, "pipeline sets {sets_before} -> {sets_after}");
            let lit = was.chunks(4).filter(|p| p[3] != 0).count();
            assert!(lit > (SIDE * SIDE / 2) as usize, "the scene covers little: {lit} pixels");
            let kinds: std::collections::HashSet<u8> = was.chunks(4).map(|p| p[3]).collect();
            assert!(kinds.len() >= 4, "not every pipeline is seen: {kinds:?}");
            let differ = was.chunks(4).zip(is.chunks(4)).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "pixels differ between the title's order and the sorted one");
            // And an order that is not the title's gives another picture
            // where depth does not decide: the test would see a difference.
            let mut blended = stream.clone();
            let mut i = 0;
            while i < blended.len() {
                let (op, len) = (blended[i] & 0xffff, (blended[i] >> 16) as usize);
                if op == GRAPHICS_CONSTANTS {
                    // All at one depth: the last drawn wins (less-equal), or
                    // the first (less).
                    blended[i + 5] = blended[i + 5] & !0xffff_ffff | u64::from(0.5f32.to_bits());
                }
                i += 1 + len;
            }
            let (out, _) = sorted(&blended, 1, 3);
            let (was, _) = draw(&blended);
            let (is, _) = draw(&out);
            let differ = was.chunks(4).zip(is.chunks(4)).filter(|(a, b)| a != b).count();
            eprintln!("sorted on WARP: 240 draws, pipeline sets {sets_before} -> {sets_after}, picture equal; with every draw at one depth {differ} pixels differ (ties)");
            assert!(differ > 0, "ties did not show: the comparison sees nothing");
        }
    }
}
