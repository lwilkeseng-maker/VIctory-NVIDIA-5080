//! Shadow maps drawn anew every so many frames only (`VICTORY_SHADOW_RATE=<n>`,
//! off by default; `VICTORY_AB=<s>,VICTORY_SHADOW_RATE` turns it on and off
//! list by list, at 2 if no rate is given).
//!
//! Why: the card's time for the title's lists goes with its commands and the
//! state changes between them, and the frame maps of 2026-11-30
//! (`VICTORY_FRAME_MAP`) show where they are: 28-35 % of a frame's draws and
//! dispatches, 16-23 % of its pipeline changes and 42-51 % of its table and
//! view sets (80 % looking at a wall) are draws into depth targets no colour
//! is ever bound with: shadow maps. Most of it is one target of four parts,
//! each drawn by a list of its own through a viewport of its own, 1,200 to
//! 1,950 draws a frame together; some smaller ones (lights) hold 100 to 900.
//! A shadow map of a frame ago is still the light's view of nearly the same
//! scene.
//!
//! What is done, on the written-down calls before they are translated (as
//! `sort` does): a pass that has a depth view bound and no colour is one into
//! a part of its target, named by the view and the viewport of its first
//! draw. A part is drawn in one of `n` times it comes up, the parts of a
//! target in turn (not all in the same frame); the other times its draws are
//! left out of the stream, and all else of the pass stays (state, barriers,
//! dispatches, copies: the translation sets state on the card only for a
//! draw, so the sets go with the draws). What the target held is still there
//! and the title samples it as ever.
//!
//! The title clears such a target whole, once, in whichever list; that clear
//! and a part's pass may be translated in any order, by different threads.
//! So a paced target's clear is taken from the title's list and given to the
//! parts: the title's clear is left out, and a pass that is drawn clears the
//! rectangle of its viewport before its first draw, with the title's values.
//! A pass and its clear are thus decided at one place, and a part left out
//! is never cleared.
//!
//! Each condition needed, and what stands for it:
//! - the target is never bound with a colour target nor read-only (the
//!   scene's depth is; it is never paced);
//! - the title was seen to clear it, [`LEARN`] times, and each part came
//!   from one list per clear (two lists into one part would clear each
//!   other's draws: such a target is left alone, and the log says so);
//! - by default the target has two parts or more that differ in their
//!   rectangle (an atlas: the sun's cascades), and the first
//!   `VICTORY_SHADOW_NEAR=<k>` of them (1; from the top, then from the left)
//!   are drawn every frame: the cascade around the camera shows a frame's lag
//!   first. `VICTORY_SHADOW_ALL=1` paces targets of one rectangle too (a
//!   light's map, each view of it a part); those may be handed from one light
//!   to another by the title, which this cannot see;
//! - a part is never left out the first time it comes up, nor in the first
//!   frame after its target was learned, nor when it did not come up for
//!   more than [`GAP`] frames; a part not seen before (another viewport,
//!   size or view) is drawn and cleared and the target learned anew; a
//!   target not seen for [`AWAY`] frames is learned anew.
//!
//! What may differ: a part left out holds the shadows of up to `n - 1`
//! frames ago, while the title samples it with this frame's matrices. Where
//! the camera or a caster moved since, shadows in that part lag or shift by
//! that movement (far cascades: less than a texel walking; more driving or
//! on a cut), and a moving caster's shadow steps at 1/n of the frame rate.
//! A part the title stops drawing while still sampling it keeps its last
//! content until [`GAP`] frames are over (then it is cleared).
//!
//! Dropped on the way (frame maps of 2026-11-30): putting compute dispatches
//! of one pipeline together. The 1,650-2,000 pipeline changes between
//! dispatches are not two pipelines taking turns: four passes hold 1,050 of
//! them, each a row of 83-307 pipelines dispatched once to three times
//! (indirect), and what each reads of the one before is not known here. And
//! leaving out empty indirect executions with their state: whether one is
//! empty stands in the card's memory when the list runs, not here.

use super::sort::Look;
use super::*;
use std::collections::HashMap;
use std::sync::LazyLock;

/// Clears of a target seen before it is paced.
const LEARN: u32 = 6;
/// Frames a part may not have come up for and still be left out.
const GAP: u64 = 3;
/// Frames a target may not have been seen for and still be known.
const AWAY: u64 = 8;
/// Clears after which a target that cannot be paced is looked at anew.
const AGAIN: u32 = 256;

/// One part in how many times a part is drawn (0: every time, nothing is
/// done).
pub(super) fn rate() -> u32 {
    static ASKED: OnceLock<u32> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        match std::env::var("VICTORY_SHADOW_RATE").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
            Some(n) if n >= 2 => n.min(16),
            _ => 0,
        }
    });
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_SHADOW_RATE") {
        return if on { asked.max(2) } else { 0 };
    }
    asked
}

/// What is asked for.
#[derive(Clone, Copy)]
pub(super) struct Asked {
    pub(super) rate: u32,
    /// Parts of an atlas drawn every time (from the top, then the left).
    pub(super) near: usize,
    /// Targets of one rectangle are paced too.
    pub(super) all: bool,
}

impl Asked {
    pub(super) fn now() -> Self {
        static REST: OnceLock<(usize, bool)> = OnceLock::new();
        let (near, all) = *REST.get_or_init(|| {
            (
                std::env::var("VICTORY_SHADOW_NEAR").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1usize),
                std::env::var_os("VICTORY_SHADOW_ALL").is_some_and(|v| v == "1"),
            )
        });
        Asked { rate: rate(), near, all }
    }
}

/// Since the last line of the log: passes left out, their draws, pipeline
/// sets and table and view sets that went with them (as the title has them);
/// passes of paced parts drawn; clears of the title's left out, rectangles
/// cleared in their place.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    let changes = crate::ab::bit("VICTORY_SHADOW_RATE").is_some();
    #[cfg(not(any(feature = "diagnostics", feature = "ab")))]
    let changes = false;
    if rate() == 0 && !changes {
        return;
    }
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    let (mut paced, mut parts, mut learning, mut refused, mut barred) = (0, 0, 0, 0, 0);
    for t in held(&KNOWN).targets.values() {
        match t {
            t if t.barred => barred += 1,
            t if t.engaged => {
                paced += 1;
                parts += t.slots.len();
            }
            t if t.refused => refused += 1,
            _ => learning += 1,
        }
    }
    tracing::info!(
        "shadow passes per frame (VICTORY_SHADOW_RATE={}): {:.1} left out with {:.0} draws, {:.0} pipeline sets and {:.0} table and view sets; {:.1} of paced parts drawn; {:.1} clears of the title's left out, {:.1} rectangles cleared in their place; depth targets: {paced} paced ({parts} parts), {learning} being learned, {refused} left alone (one rectangle, or lists and clears do not go one to one), {barred} bound with colour or read-only",
        rate(),
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6]
    );
}

/// A part of a target: what one pass draws into.
struct Slot {
    /// Of the view's description.
    view: u64,
    /// Of the viewport: left, top, right, bottom.
    rect: [i32; 4],
    /// Lists that drew into it while the target was learned.
    lists: u32,
    /// Times it came up since the target is paced.
    came: u64,
    /// The frame it came up in last.
    seen: u64,
    /// It holds what a pass of ours drew since the target is paced.
    valid: bool,
}

/// A depth target some pass had bound.
#[derive(Default)]
struct Target {
    /// Bound with colour or read-only: never paced.
    barred: bool,
    engaged: bool,
    /// Said in the log that it is left alone.
    refused: bool,
    slots: Vec<Slot>,
    /// Clears of the title's while it is learned, by view.
    clears: Vec<(u64, u32)>,
    /// The title's last clear: flags and stencil, depth.
    clear: [u64; 2],
    seen: u64,
}

impl Target {
    fn learn_anew(&mut self) {
        self.engaged = false;
        self.slots.clear();
        self.clears.clear();
    }

    /// Seen in frame `now`: learned anew after a while away.
    fn touch(&mut self, now: u64) {
        if now > self.seen + AWAY && !self.barred {
            self.learn_anew();
        }
        self.seen = self.seen.max(now);
    }

    /// Rectangles that differ among its parts.
    fn rects(&self) -> usize {
        let mut rects: Vec<[i32; 4]> = self.slots.iter().map(|s| s.rect).collect();
        rects.sort_unstable();
        rects.dedup();
        rects.len()
    }

    /// Where part `at` stands among the parts (from the top, then the left,
    /// then by view), and its rectangle among the rectangles.
    fn rank(&self, at: usize) -> (usize, usize) {
        let place = |s: &Slot| (s.rect[1], s.rect[0], s.rect[3], s.rect[2]);
        let me = &self.slots[at];
        let before = self.slots.iter().filter(|s| (place(s), s.view) < (place(me), me.view)).count();
        let mut rects: Vec<_> = self.slots.iter().map(place).filter(|&p| p < place(me)).collect();
        rects.sort_unstable();
        rects.dedup();
        (before, rects.len())
    }

    /// Whether every part came from one list per clear of the title's.
    fn one_to_one(&self) -> bool {
        !self.slots.is_empty()
            && self.slots.iter().all(|s| {
                let clears = match self.clears.iter().find(|c| c.0 == s.view) {
                    Some(c) => c.1,
                    None if self.clears.len() == 1 => self.clears[0].1,
                    None => return false,
                };
                s.lists.abs_diff(clears) <= 1
            })
    }
}

/// The depth targets seen, by resource.
#[derive(Default)]
pub(super) struct Known {
    targets: HashMap<u64, Target>,
}

static KNOWN: LazyLock<Arc<Mutex<Known>>> = LazyLock::new(Arc::default);

const fn head(op: u64, len: usize) -> u64 {
    op | (len as u64) << 16
}

fn mix(h: u64, w: u64) -> u64 {
    (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95)
}

/// Of a view's record, the resource left out.
fn view_of(record: &[u64]) -> u64 {
    record.iter().enumerate().filter(|&(k, _)| k != 1).fold(1, |h, (_, &w)| mix(h, w))
}

fn inside(inner: [i32; 4], outer: [i32; 4]) -> bool {
    inner[0] >= outer[0] && inner[1] >= outer[1] && inner[2] <= outer[2] && inner[3] <= outer[3]
}

/// A rectangle as two words of a stream (`Rect`'s layout).
fn rect_words(r: [i32; 4]) -> [u64; 2] {
    let pair = |a: i32, b: i32| u64::from(a as u32) | u64::from(b as u32) << 32;
    [pair(r[0], r[1]), pair(r[2], r[3])]
}

fn rect_of(w: &[u64]) -> [i32; 4] {
    [w[0] as u32 as i32, (w[0] >> 32) as u32 as i32, w[1] as u32 as i32, (w[1] >> 32) as u32 as i32]
}

/// A clear of `rect` through the view `record`, with the title's values.
fn put_clear(out: &mut Vec<u64>, clear: [u64; 2], record: &[u64; RECORD], rect: [i32; 4]) {
    out.push(head(CLEAR_DSV, 3 + RECORD + 2));
    out.extend_from_slice(&[1, clear[0], clear[1]]);
    out.extend_from_slice(record);
    out.extend_from_slice(&rect_words(rect));
}

#[derive(Clone, Copy, PartialEq)]
enum Doing {
    /// No draw of the pass came yet.
    Undecided,
    Through,
    Skip,
}

/// The pass under way, if it draws depth alone.
struct Pass {
    resource: u64,
    record: [u64; RECORD],
    view: u64,
    doing: Doing,
}

/// One list's stream as it goes by.
pub(super) struct Pacer {
    asked: Asked,
    known: Arc<Mutex<Known>>,
    /// The frame the list was begun in.
    now: u64,
    viewport: Option<[i32; 4]>,
    /// Set since the pass began.
    viewport_fresh: bool,
    pass: Option<Pass>,
    /// What this list did with the parts it drew into: resource, view,
    /// rectangle, whether left out.
    decided: Vec<(u64, u64, [i32; 4], bool)>,
    pipeline: u64,
    /// The pipeline of the last draw left out, and table and view sets since
    /// the last draw.
    left_out: u64,
    tables: u64,
    counts: [u64; 7],
}

impl Pacer {
    pub(super) fn new(asked: Asked, now: u64) -> Box<Self> {
        Self::with(asked, now, KNOWN.clone())
    }

    fn with(asked: Asked, now: u64, known: Arc<Mutex<Known>>) -> Box<Self> {
        Box::new(Pacer {
            asked,
            known,
            now,
            viewport: None,
            viewport_fresh: false,
            pass: None,
            decided: Vec::new(),
            pipeline: 0,
            left_out: 0,
            tables: 0,
            counts: [0; 7],
        })
    }

    /// Its counts go to the line.
    fn count(&mut self) {
        // (The tests look at them here; a list is closed once.)
        #[cfg(not(test))]
        for (total, n) in COUNTS.iter().zip(std::mem::take(&mut self.counts)) {
            if n != 0 {
                total.fetch_add(n, Relaxed);
            }
        }
    }

    /// Runs `stream` (whole calls of one list, in order) through: `out` gets
    /// the stream to translate in its place.
    pub(super) fn feed(&mut self, stream: &[u64], out: &mut Vec<u64>, look: &impl Look) {
        const P: fn(Plain) -> u64 = |p| p as u64;
        let mut i = 0;
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let Some(whole) = stream.get(i..i + 1 + len) else {
                // (Never: streams hold whole calls.)
                self.pass = None;
                out.extend_from_slice(&stream[i..]);
                return;
            };
            let w = &whole[1..];
            i += 1 + len;
            match op {
                RESET => {
                    self.pass = None;
                    self.viewport = None;
                    self.decided.clear();
                    self.pipeline = w.first().copied().unwrap_or(0);
                }
                CLOSE => {
                    self.pass_ends(out, look);
                    self.count();
                }
                TARGETS => {
                    self.pass_ends(out, look);
                    out.extend_from_slice(whole);
                    self.pass_begins(w);
                    continue;
                }
                VIEWPORTS => {
                    self.viewport = viewport(w);
                    self.viewport_fresh = true;
                }
                CLEAR_DSV => {
                    self.clear(whole, out, look);
                    continue;
                }
                n if n == P(Plain::SET_PIPELINE) => self.pipeline = w.first().copied().unwrap_or(0),
                n if n == P(Plain::GRAPHICS_TABLE) || n == P(Plain::GRAPHICS_VIEW) => self.tables += 1,
                n if self.pass.is_some() => {
                    let draw = n == P(Plain::DRAW)
                        || n == P(Plain::DRAW_INDEXED)
                        || n == P(Plain::DISPATCH_MESH)
                        || n == P(Plain::DISPATCH_MESH_X)
                        || n == P(Plain::EXECUTE_INDIRECT) && look.indirect_draws(w.first().copied().unwrap_or(0)) == Some(true);
                    if draw && self.draw(out, look) {
                        continue;
                    }
                }
                _ => {}
            }
            out.extend_from_slice(whole);
        }
    }

    /// Targets are bound (`w`: the call's words): a pass of depth alone
    /// begins, or the depth target is one never paced.
    fn pass_begins(&mut self, w: &[u64]) {
        self.viewport_fresh = false;
        self.left_out = 0;
        if w.len() < 3 || w[2] == 0 {
            return;
        }
        let n = (w[0] as usize).min(8);
        let Some(record) = w.get(3 + n * RECORD..3 + (n + 1) * RECORD) else { return };
        let resource = record[1];
        if resource == 0 {
            return;
        }
        const READ_ONLY_DEPTH: u64 = 1;
        let colours = w[1] & ((1 << n) - 1) != 0;
        let read_only = record[0] >> 32 != 0 && record[3] & READ_ONLY_DEPTH != 0;
        let mut known = held(&self.known);
        if known.targets.len() > 4096 {
            // (Never: a title has some dozens.)
            known.targets.clear();
        }
        let target = known.targets.entry(resource).or_default();
        if colours || read_only {
            target.barred = true;
            target.learn_anew();
            return;
        }
        if target.barred {
            return;
        }
        target.touch(self.now);
        drop(known);
        let mut kept = [0u64; RECORD];
        kept.copy_from_slice(record);
        self.pass = Some(Pass { resource, record: kept, view: view_of(record), doing: Doing::Undecided });
    }

    /// The pass ends: one without a draw whose viewport was set in it is
    /// decided now (drawn, its part is cleared as the title would have it).
    fn pass_ends(&mut self, out: &mut Vec<u64>, look: &impl Look) {
        if self.pass.as_ref().is_some_and(|p| p.doing == Doing::Undecided) && self.viewport_fresh {
            self.decide(out, look);
        }
        self.pass = None;
    }

    /// A draw in a pass of depth alone: whether it is left out.
    fn draw(&mut self, out: &mut Vec<u64>, look: &impl Look) -> bool {
        if self.pass.as_ref().is_some_and(|p| p.doing == Doing::Undecided) {
            self.decide(out, look);
        }
        let tables = std::mem::take(&mut self.tables);
        if self.pass.as_ref().is_none_or(|p| p.doing != Doing::Skip) {
            return false;
        }
        self.counts[1] += 1;
        self.counts[2] += u64::from(self.left_out != self.pipeline);
        self.counts[3] += tables;
        self.left_out = self.pipeline;
        true
    }

    /// What is done with the pass under way: drawn (cleared first, if the
    /// target is paced) or left out.
    fn decide(&mut self, out: &mut Vec<u64>, look: &impl Look) {
        let Some(pass) = &mut self.pass else { return };
        pass.doing = Doing::Through;
        let Some(rect) = self.viewport else { return };
        let (resource, view) = (pass.resource, pass.view);
        if let Some(&(.., skip)) = self.decided.iter().find(|d| (d.0, d.1, d.2) == (resource, view, rect)) {
            if skip {
                pass.doing = Doing::Skip;
                self.counts[0] += 1;
            }
            return;
        }
        let mut known = held(&self.known);
        let Some(target) = known.targets.get_mut(&resource).filter(|t| !t.barred) else { return };
        let was_paced = target.engaged;
        let at = match target.slots.iter().position(|s| s.view == view && s.rect == rect) {
            Some(at) => at,
            None => {
                if target.engaged {
                    // A part not seen before: the target is another one now.
                    target.learn_anew();
                    tracing::debug!(texture = %look.texture_text(resource), ?rect, "a depth target's parts changed: learned anew (VICTORY_SHADOW_RATE)");
                }
                target.slots.push(Slot { view, rect, lists: 0, came: 0, seen: self.now, valid: false });
                target.slots.len() - 1
            }
        };
        let mut skip = false;
        if target.engaged {
            let (rank, rect_rank) = target.rank(at);
            let paced = if target.rects() >= 2 { rect_rank >= self.asked.near } else { self.asked.all };
            let slot = &mut target.slots[at];
            let gap = self.now.saturating_sub(slot.seen);
            slot.seen = slot.seen.max(self.now);
            slot.came += 1;
            let rate = u64::from(self.asked.rate.max(1));
            skip = paced && slot.valid && gap <= GAP && (slot.came + rank as u64) % rate != 0;
            if !skip {
                slot.valid = true;
                put_clear(out, target.clear, &pass.record, rect);
                self.counts[6] += 1;
                self.counts[4] += u64::from(paced);
            }
        } else {
            let slot = &mut target.slots[at];
            slot.lists += 1;
            slot.seen = slot.seen.max(self.now);
            if was_paced {
                // The title's clear of this frame may have been left out.
                put_clear(out, target.clear, &pass.record, rect);
                self.counts[6] += 1;
            }
        }
        drop(known);
        self.decided.push((resource, view, rect, skip));
        if skip {
            pass.doing = Doing::Skip;
            self.counts[0] += 1;
        }
    }

    /// A depth clear of the title's (`whole`: the call). Of a target being
    /// learned it is counted, and the target paced once enough is known; of
    /// a paced target it is left out (its parts clear themselves), but for
    /// rectangles in none of the parts and parts that came up no more.
    fn clear(&mut self, whole: &[u64], out: &mut Vec<u64>, look: &impl Look) {
        let w = &whole[1..];
        let Some(record) = w.get(3..3 + RECORD) else {
            out.extend_from_slice(whole);
            return;
        };
        let (resource, view, count) = (record[1], view_of(record), w[0] as usize);
        let mut known = held(&self.known);
        let Some(target) = known.targets.get_mut(&resource).filter(|t| !t.barred) else {
            out.extend_from_slice(whole);
            return;
        };
        target.touch(self.now);
        const DEPTH: u64 = 1;
        if w[1] & DEPTH == 0 {
            // (Stencil alone: not what the parts are cleared with.)
            out.extend_from_slice(whole);
            return;
        }
        target.clear = [w[1], w[2]];
        if !target.engaged {
            out.extend_from_slice(whole);
            match target.clears.iter_mut().find(|c| c.0 == view) {
                Some(c) => c.1 += 1,
                None => target.clears.push((view, 1)),
            }
            let clears: u32 = target.clears.iter().map(|c| c.1).sum();
            if clears < LEARN {
                return;
            }
            let fits = target.one_to_one() && (target.rects() >= 2 || self.asked.all);
            if fits {
                target.engaged = true;
                target.refused = false;
                for slot in &mut target.slots {
                    slot.valid = false;
                    // The parts count their turns together: one whose pass
                    // of this frame went by already comes up next a frame
                    // later than the others.
                    slot.came = u64::from(slot.seen >= self.now);
                }
                let parts: Vec<String> = (0..target.slots.len())
                    .map(|at| {
                        let (s, (_, rect_rank)) = (&target.slots[at], target.rank(at));
                        let paced = if target.rects() >= 2 { rect_rank >= self.asked.near } else { self.asked.all };
                        format!("{:?}{}", s.rect, if paced { "" } else { " (every frame)" })
                    })
                    .collect();
                tracing::info!(
                    texture = %look.texture_text(resource),
                    parts = %parts.join(" "),
                    "a shadow target is paced: each part drawn one time in {} (VICTORY_SHADOW_RATE)",
                    self.asked.rate
                );
            } else if clears >= 4 * LEARN {
                if !target.refused {
                    target.refused = true;
                    let lists: Vec<u32> = target.slots.iter().map(|s| s.lists).collect();
                    tracing::info!(
                        texture = %look.texture_text(resource),
                        rectangles = target.rects(),
                        clears,
                        ?lists,
                        "a depth target is not paced: one rectangle (VICTORY_SHADOW_ALL=1 for those), or its parts' lists and its clears do not go one to one (VICTORY_SHADOW_RATE)"
                    );
                }
                if clears >= AGAIN {
                    target.slots.clear();
                    target.clears.clear();
                }
            }
            return;
        }
        // Parts that came up no more hold nothing the title drew this frame.
        let mut gone = Vec::new();
        for slot in &mut target.slots {
            if slot.valid && slot.view == view && self.now > slot.seen + GAP {
                slot.valid = false;
                gone.push(slot.rect);
            }
        }
        let rects: Vec<[i32; 4]> = (0..count)
            .filter_map(|k| w.get(3 + RECORD + 2 * k..3 + RECORD + 2 * k + 2).map(rect_of))
            .filter(|&r| !target.slots.iter().any(|s| inside(r, s.rect)))
            .chain(gone)
            .collect();
        drop(known);
        self.counts[5] += 1;
        if rects.is_empty() {
            return;
        }
        out.push(head(CLEAR_DSV, 3 + RECORD + 2 * rects.len()));
        out.extend_from_slice(&[rects.len() as u64, w[1], w[2]]);
        out.extend_from_slice(record);
        for r in rects {
            out.extend_from_slice(&rect_words(r));
        }
    }
}

/// The first viewport of a call's words as a rectangle of pixels.
fn viewport(w: &[u64]) -> Option<[i32; 4]> {
    if w.len() < 3 || w[0] == 0 {
        return None;
    }
    let f = |word: u64, high: bool| f32::from_bits((word >> if high { 32 } else { 0 }) as u32);
    let (x, y, width, height) = (f(w[1], false), f(w[1], true), f(w[2], false), f(w[2], true));
    let fine = |v: f32| v.is_finite() && (0.0..=65536.0).contains(&v);
    if !(fine(x) && fine(y) && fine(width) && fine(height) && width >= 1.0 && height >= 1.0) {
        return None;
    }
    Some([x.floor() as i32, y.floor() as i32, (x + width).ceil() as i32, (y + height).ceil() as i32])
}

#[cfg(test)]
mod tests {
    use super::super::sort::tests::{Fake, P, put};
    use super::*;

    const SUN: u64 = 0x7000;
    const ASKED: Asked = Asked { rate: 2, near: 1, all: false };
    /// Frames after which the sun of the tests is paced: its first clear
    /// comes before any pass named the target, and is not counted.
    const LEARNED: u64 = LEARN as u64 + 1;

    fn record(resource: u64, slice: u64) -> [u64; RECORD] {
        let mut r = [0u64; RECORD];
        r[0] = 1 << 32;
        r[1] = resource;
        r[4] = slice;
        r
    }

    fn targets(s: &mut Vec<u64>, colours: usize, depth: [u64; RECORD]) {
        let mut args = vec![colours as u64, (1 << colours) - 1, 1];
        for k in 0..colours {
            args.extend_from_slice(&record(0x100 + k as u64, 0));
        }
        args.extend_from_slice(&depth);
        put(s, TARGETS, &args);
    }

    fn view(s: &mut Vec<u64>, x: f32, y: f32, w: f32, h: f32) {
        let pair = |a: f32, b: f32| u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32;
        put(s, VIEWPORTS, &[1, pair(x, y), pair(w, h), pair(0.0, 1.0)]);
    }

    fn clear(s: &mut Vec<u64>, depth: [u64; RECORD], rects: &[[i32; 4]]) {
        let mut args = vec![rects.len() as u64, 1, u64::from(0.5f32.to_bits())];
        args.extend_from_slice(&depth);
        for &r in rects {
            args.extend_from_slice(&rect_words(r));
        }
        put(s, CLEAR_DSV, &args);
    }

    /// A list that draws `draws` times into the part of `resource` at row
    /// `row` (1024 pixels each), in two passes, state and a dispatch between;
    /// `clears`: it begins with the title's clear of the whole target.
    fn cascade(resource: u64, row: u32, draws: u64, clears: bool) -> Vec<u64> {
        let mut s = Vec::new();
        put(&mut s, RESET, &[9]);
        if clears {
            clear(&mut s, record(resource, 0), &[]);
        }
        put(&mut s, P(Plain::DISPATCH), &[1, 1, 1]);
        targets(&mut s, 0, record(resource, 0));
        view(&mut s, 0.0, 1024.0 * row as f32, 1024.0, 1024.0);
        put(&mut s, BARRIER, &[0]);
        for i in 0..draws {
            if i == draws / 2 {
                targets(&mut s, 0, record(resource, 0));
                put(&mut s, P(Plain::DISPATCH), &[2, 1, 1]);
            }
            put(&mut s, P(Plain::SET_PIPELINE), &[10 + i % 3]);
            put(&mut s, P(Plain::GRAPHICS_TABLE), &[1, 0x5000 + i]);
            put(&mut s, GRAPHICS_CONSTANTS, &[4 << 32, 1, i]);
            match i % 3 {
                0 => put(&mut s, P(Plain::DISPATCH_MESH), &[3, 1, 1]),
                1 => put(&mut s, P(Plain::DRAW_INDEXED), &[3, 1, i, 0, 0]),
                _ => put(&mut s, P(Plain::EXECUTE_INDIRECT), &[7, 1, 0x40, i, 0, 0]),
            }
        }
        put(&mut s, CLOSE, &[]);
        s
    }

    fn calls(stream: &[u64]) -> Vec<&[u64]> {
        let (mut i, mut calls) = (0, Vec::new());
        while i < stream.len() {
            let len = (stream[i] >> 16) as usize;
            calls.push(&stream[i..i + 1 + len]);
            i += 1 + len;
        }
        calls
    }

    fn op(call: &[u64]) -> u64 {
        call[0] & 0xffff
    }

    fn is_draw(call: &[u64]) -> bool {
        [P(Plain::DRAW), P(Plain::DRAW_INDEXED), P(Plain::DISPATCH_MESH), P(Plain::EXECUTE_INDIRECT)].contains(&op(call))
    }

    /// The stream as it comes out, fed in `pieces` cut at calls.
    fn paced(known: &Arc<Mutex<Known>>, asked: Asked, now: u64, stream: &[u64], pieces: usize) -> (Vec<u64>, [u64; 7]) {
        let mut pacer = Pacer::with(asked, now, known.clone());
        let mut out = Vec::new();
        let cuts: Vec<usize> = calls(stream).iter().scan(0, |at, c| { *at += c.len(); Some(*at) }).collect();
        let step = (cuts.len() / pieces).max(1);
        let mut from = 0;
        for &cut in cuts.iter().skip(step - 1).step_by(step).chain(std::iter::once(&stream.len())) {
            pacer.feed(&stream[from..cut], &mut out, &Fake);
            from = cut;
        }
        (out, pacer.counts)
    }

    /// Frames `from..to` of a sun of four parts, a list each, the first with
    /// the title's clear: per frame and part, the stream that came out.
    fn sun(known: &Arc<Mutex<Known>>, asked: Asked, frames: std::ops::Range<u64>, pieces: usize) -> Vec<Vec<(Vec<u64>, Vec<u64>, [u64; 7])>> {
        frames
            .map(|f| {
                // (Translated in another order than recorded, as threads do.)
                let mut rows: Vec<u32> = (0..4).collect();
                rows.rotate_left(f as usize % 4);
                let mut frame: Vec<_> = rows
                    .into_iter()
                    .map(|row| {
                        let stream = cascade(SUN, row, 6 + u64::from(row), row == 0);
                        let (out, counts) = paced(known, asked, f, &stream, pieces);
                        (row, (stream, out, counts))
                    })
                    .collect();
                frame.sort_by_key(|x| x.0);
                frame.into_iter().map(|x| x.1).collect()
            })
            .collect()
    }

    fn without(stream: &[u64], gone: impl Fn(&[u64]) -> bool) -> Vec<u64> {
        calls(stream).into_iter().filter(|c| !gone(c)).flatten().copied().collect()
    }

    #[test]
    fn a_target_is_drawn_as_the_title_has_it_while_it_is_learned() {
        let known = Arc::default();
        for frame in sun(&known, ASKED, 0..LEARNED - 1, 3) {
            for (stream, out, counts) in frame {
                assert_eq!(stream, out);
                assert_eq!(counts, [0; 7]);
            }
        }
        assert!(!held(&known).targets[&SUN].engaged);
        // The frame whose clear makes it paced: the title's clear stays and
        // nothing is left out.
        for frame in sun(&known, ASKED, LEARNED - 1..LEARNED, 3) {
            for (stream, out, counts) in frame {
                assert_eq!(without(&stream, |c| op(c) == CLEAR_DSV), without(&out, |c| op(c) == CLEAR_DSV));
                assert_eq!(counts[..4], [0; 4]);
                assert!(calls(&stream).iter().filter(|c| op(c) == CLEAR_DSV).all(|c| calls(&out).contains(c)));
            }
        }
        assert!(held(&known).targets[&SUN].engaged);
    }

    #[test]
    fn parts_take_turns_and_all_that_is_not_a_draw_stays() {
        for pieces in [1, 5] {
            let known = Arc::default();
            sun(&known, ASKED, 0..LEARNED, pieces);
            let frames = sun(&known, ASKED, LEARNED..LEARNED + 9, pieces);
            let mut drawn = [0u32; 4];
            for (f, frame) in frames.iter().enumerate() {
                let mut left_out = 0;
                for (row, (stream, out, counts)) in frame.iter().enumerate() {
                    let skipped = !calls(out).iter().any(|c| is_draw(c));
                    // The title's clear is gone from the stream either way.
                    let body = without(stream, |c| op(c) == CLEAR_DSV);
                    if skipped {
                        // All but the draws, in order.
                        assert_eq!(out, &without(&body, is_draw), "frame {f} part {row}");
                        assert_eq!(counts[..4], [2, 6 + row as u64, 6 + row as u64, 6 + row as u64]);
                        left_out += 1;
                    } else {
                        // All of it, in order, and the part cleared once
                        // before its first draw, with the title's values.
                        assert_eq!(&without(out, |c| op(c) == CLEAR_DSV), &body, "frame {f} part {row}");
                        let all = calls(out);
                        let clears: Vec<usize> = (0..all.len()).filter(|&k| op(all[k]) == CLEAR_DSV).collect();
                        assert_eq!(clears.len(), 1);
                        assert!(clears[0] < all.iter().position(|c| is_draw(c)).unwrap());
                        assert!(clears[0] > all.iter().position(|c| op(c) == TARGETS).unwrap());
                        let c = &all[clears[0]][1..];
                        assert_eq!(c[..3], [1, 1, u64::from(0.5f32.to_bits())]);
                        assert_eq!(c[3..3 + RECORD], record(SUN, 0));
                        assert_eq!(rect_of(&c[3 + RECORD..]), [0, 1024 * row as i32, 1024, 1024 * (row as i32 + 1)]);
                        drawn[row] += 1;
                    }
                    assert!(row != 0 || !skipped, "the part around the camera was left out");
                }
                // In turn: never all three in one frame.
                assert!((1..=2).contains(&left_out), "frame {f}: {left_out} parts left out");
            }
            // Nine frames: every other one (two of the parts once more, the
            // first time they come up since the target is paced).
            assert_eq!(drawn, [9, 4, 5, 5]);
        }
    }

    #[test]
    fn a_higher_rate_and_no_part_kept_near() {
        let known = Arc::default();
        let asked = Asked { rate: 3, near: 0, all: false };
        sun(&known, asked, 0..LEARNED, 1);
        let frames = sun(&known, asked, LEARNED..LEARNED + 13, 1);
        let mut drawn = [0u32; 4];
        for frame in &frames {
            for (row, (_, out, _)) in frame.iter().enumerate() {
                drawn[row] += u32::from(calls(out).iter().any(|c| is_draw(c)));
            }
        }
        // One time in three each; the three learned last once more, when
        // they first came up.
        assert_eq!(drawn, [4, 5, 5, 5]);
    }

    #[test]
    fn the_scene_depth_and_targets_of_one_rectangle_are_left_alone() {
        let known = Arc::default();
        const MAIN: u64 = 0x8000;
        const LIGHT: u64 = 0x9000;
        for f in 0..40 {
            // The scene's depth: a pass of depth alone, then one with colour.
            let mut s = Vec::new();
            put(&mut s, RESET, &[9]);
            clear(&mut s, record(MAIN, 0), &[]);
            for part in 0..2 {
                targets(&mut s, 0, record(MAIN, 0));
                view(&mut s, 800.0 * part as f32, 0.0, 800.0, 900.0);
                put(&mut s, P(Plain::DRAW), &[3, 1, 0, 0]);
            }
            targets(&mut s, 2, record(MAIN, 0));
            put(&mut s, P(Plain::DRAW), &[3, 1, 0, 0]);
            put(&mut s, CLOSE, &[]);
            let (out, counts) = paced(&known, ASKED, f, &s, 1);
            assert_eq!((out, counts), (s, [0; 7]), "frame {f}");
            // A light's map: one rectangle.
            let s = cascade(LIGHT, 0, 5, true);
            let (out, counts) = paced(&known, ASKED, f, &s, 1);
            assert_eq!((out, counts), (s, [0; 7]), "frame {f}");
        }
        let known = held(&known);
        assert!(known.targets[&MAIN].barred && !known.targets[&MAIN].engaged);
        assert!(known.targets[&LIGHT].refused && !known.targets[&LIGHT].engaged);
    }

    #[test]
    fn views_of_one_rectangle_are_paced_when_asked_for() {
        let known = Arc::default();
        const LIGHT: u64 = 0x9000;
        let asked = Asked { rate: 2, near: 1, all: true };
        let mut drawn = [0u32; 3];
        for f in 0..LEARNED + 8 {
            // Three views (slices) of a light's map in one list, each
            // cleared by the title in its pass.
            let mut s = Vec::new();
            put(&mut s, RESET, &[9]);
            view(&mut s, 0.0, 0.0, 512.0, 512.0);
            for slice in 0..3 {
                targets(&mut s, 0, record(LIGHT, slice));
                clear(&mut s, record(LIGHT, slice), &[]);
                put(&mut s, P(Plain::DRAW), &[3, 1, slice, 0]);
            }
            put(&mut s, CLOSE, &[]);
            let (out, _) = paced(&known, asked, f, &s, 1);
            let all = calls(&out);
            for slice in 0..3u64 {
                let draw = all.iter().position(|c| is_draw(c) && c[3] == slice);
                drawn[slice as usize] += u32::from(draw.is_some());
                // A view drawn is cleared before it, through itself; one
                // left out is not cleared.
                let cleared = all.iter().position(|c| op(c) == CLEAR_DSV && c[4..4 + RECORD] == record(LIGHT, slice));
                assert_eq!(draw.is_some(), cleared.is_some(), "frame {f} view {slice}");
                assert!(draw.is_none_or(|d| cleared.unwrap() < d));
            }
        }
        // Learned in two frames (three clears each), then every other time.
        assert!(drawn.iter().all(|&d| (7..=9).contains(&d)), "{drawn:?}");
    }

    #[test]
    fn two_lists_into_one_part_are_never_paced() {
        let known = Arc::default();
        for f in 0..40 {
            for (list, row) in [(0, 0), (1, 0), (2, 1), (3, 1)] {
                let s = cascade(SUN, row, 4, list == 0);
                let (out, counts) = paced(&known, ASKED, f, &s, 1);
                assert_eq!((out, counts), (s, [0; 7]), "frame {f} list {list}");
            }
        }
        assert!(held(&known).targets[&SUN].refused);
    }

    #[test]
    fn a_part_that_was_away_or_is_new_is_drawn_and_cleared() {
        let known = Arc::default();
        sun(&known, ASKED, 0..LEARNED + 2, 1);
        let draws = |out: &[u64]| calls(out).iter().filter(|c| is_draw(c)).count();
        let clears = |out: &[u64]| calls(out).iter().filter(|c| op(c) == CLEAR_DSV).count();
        // A part comes up again after frames without it: drawn, whatever
        // its turn (twice in a row: one of the two would be left out).
        let next = LEARNED + 2 + GAP + 2;
        for f in [next, next + GAP + 1] {
            let s = cascade(SUN, 2, 4, false);
            let (out, _) = paced(&known, ASKED, f, &s, 1);
            assert_eq!((draws(&out), clears(&out)), (4, 1), "frame {f}");
        }
        // The title's clear clears the parts that came up no more (three
        // rectangles: all but the one just drawn), and no more than those.
        let mut s = Vec::new();
        put(&mut s, RESET, &[9]);
        clear(&mut s, record(SUN, 0), &[]);
        put(&mut s, CLOSE, &[]);
        let (out, counts) = paced(&known, ASKED, next + GAP + 2, &s, 1);
        let all = calls(&out);
        assert_eq!((all.len(), all[1][1], counts[5]), (3, 3, 1));
        // Another viewport (the title changed its atlas): drawn, cleared,
        // and the target learned anew, with the title's clears again.
        let mut s = cascade(SUN, 1, 4, true);
        let at = calls(&s).iter().take_while(|c| op(c) != VIEWPORTS).map(|c| c.len()).sum::<usize>();
        s[at + 3] = u64::from(512f32.to_bits()) | u64::from(512f32.to_bits()) << 32;
        let (out, _) = paced(&known, ASKED, next + GAP + 3, &s, 1);
        assert_eq!((draws(&out), clears(&out)), (4, 1));
        assert!(!held(&known).targets[&SUN].engaged);
        let s = cascade(SUN, 3, 4, true);
        let (out, counts) = paced(&known, ASKED, next + GAP + 4, &s, 1);
        assert_eq!((out, counts), (s, [0; 7]));
    }

    #[test]
    fn a_target_not_seen_for_a_while_is_learned_anew() {
        let known = Arc::default();
        sun(&known, ASKED, 0..LEARNED + 3, 1);
        // (As when the switch was off for a phase of an A/B run.)
        let later = LEARNED + 3 + AWAY + 1;
        for frame in sun(&known, ASKED, later..later + u64::from(LEARN) - 1, 1) {
            for (stream, out, counts) in frame {
                assert_eq!((out, counts), (stream, [0; 7]));
            }
        }
        assert!(!held(&known).targets[&SUN].engaged);
        sun(&known, ASKED, later + u64::from(LEARN) - 1..later + u64::from(LEARN), 1);
        assert!(held(&known).targets[&SUN].engaged);
    }

    #[test]
    fn the_title_s_rectangles_are_kept_where_no_part_is() {
        let known = Arc::default();
        sun(&known, ASKED, 0..LEARNED + 1, 1);
        let mut s = Vec::new();
        put(&mut s, RESET, &[9]);
        clear(&mut s, record(SUN, 0), &[[0, 1024, 1024, 2048], [0, 5000, 10, 5010], [16, 16, 32, 32]]);
        put(&mut s, CLOSE, &[]);
        let (out, _) = paced(&known, ASKED, LEARNED + 1, &s, 1);
        let all = calls(&out);
        assert_eq!(all.len(), 3);
        assert_eq!(all[1][1], 1);
        assert_eq!(rect_of(&all[1][4 + RECORD..]), [0, 5000, 10, 5010]);
    }

    #[test]
    fn a_viewport_is_read_as_a_rectangle_of_pixels() {
        let mut s = Vec::new();
        view(&mut s, 0.0, 1024.0, 1024.0, 1024.0);
        assert_eq!(viewport(&s[1..]), Some([0, 1024, 1024, 2048]));
        let mut s = Vec::new();
        view(&mut s, 0.0, f32::NAN, 1024.0, 1024.0);
        assert_eq!(viewport(&s[1..]), None);
        assert_eq!(viewport(&[0]), None);
    }
}
