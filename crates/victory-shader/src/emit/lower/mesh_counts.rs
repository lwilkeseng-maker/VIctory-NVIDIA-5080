//! A mesh program's output counts from its own allocation request
//! (`VICTORY_MESH_REAL_COUNTS=1`, off by default).
//!
//! The console takes a mesh group's counts from one message, sent once per
//! group (`s_sendmsg` GS_ALLOC_REQ, m0 = vertices | primitives << 12), by the
//! lanes of one wave and usually under a branch. DXIL wants one
//! `SetMeshOutputCounts` that every thread of the group reaches before any
//! output write, so the translation has passed the declared maxima from the
//! entry and culled every primitive slot first (`Lower::mesh_prologue`): the
//! host's rasterizer is handed every slot of every group, written or not.
//! Run 96 (2026-11-30) put ~6,125 indirect mesh draws a frame at 3-6 us each
//! on the RTX 5080, and runs 108-109 showed the card's time does not follow
//! the pixels, so the slots are worth handing back.
//!
//! With the switch, where the program allows it:
//!
//! - the lanes that send the request store its m0 in one LDS dword past the
//!   program's own (`slot`);
//! - at a point every thread of the group passes exactly once, after the
//!   request and before any export (`at`), a group barrier; then every
//!   thread reads the dword, takes the counts apart (12 bits each, clamped to
//!   the declared maxima the 32 KiB output limit left) and sets them;
//! - the cull pass runs there, bounded by the real primitive count; exports
//!   past the real counts are left out and a primitive naming a vertex past
//!   the real vertex count is culled;
//! - the null primitive the sending lane exports between the request and the
//!   point when a group has no primitives (GFX10 cannot allocate zero: the
//!   console's compilers ask for one vertex and one primitive and send it
//!   culled, `v_bfrev_b32 1`) is left out, with its vertex: the cull pass
//!   culls that slot. Only where every primitive export there is such a
//!   constant. Every one of the title's 8,765 mesh programs has this path
//!   (offline census, 2026-11-30), and all of them take the form.
//!
//! A program that does not fit (no request, several, one inside a loop, a
//! loop that may leave the program at its iteration limit, no such point, a
//! whole-wave section around the place, no LDS dword left, the request's m0
//! with no DXIL value) keeps the maxima, and the reason is noted
//! ([`take_mesh_counts`], `victory translate` lists them).

use super::*;

/// What [`take_mesh_counts`] says of a program that sets its own counts.
pub const REAL_COUNTS: &str = "real counts";

/// Host mesh programs have at most 28 KiB of group-shared memory (D3D12).
const MESH_LDS_DWORDS: u32 = 28 * 1024 / 4;

/// Where a mesh program sets its counts ([`Lower::plan_mesh_counts`]).
pub(super) struct CountsPlan {
    /// The allocation request: its block and instruction.
    alloc: Site,
    /// The point: at the start of block `.0` (`None`), or after its
    /// instruction `.1`.
    at: (usize, Option<usize>),
    /// The sending lanes' null-primitive exports, left out.
    dropped: Vec<Site>,
    /// The LDS dword the request's lanes leave m0 in.
    slot: u32,
    /// Whether the request was lowered with m0 stored.
    stored: bool,
    /// Whether the counts were set.
    set: bool,
}

thread_local! {
    /// The last mesh program this thread lowered with the switch on:
    /// [`REAL_COUNTS`], or why it kept the maxima.
    static OUTCOME: std::cell::Cell<Option<Why>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// [`mesh_real_counts_on`] for a test's thread alone.
    pub(crate) static REAL_COUNTS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_MESH_REAL_COUNTS=1` (off by default): see the module.
pub fn mesh_real_counts_on() -> bool {
    #[cfg(test)]
    if let Some(on) = REAL_COUNTS_HERE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MESH_REAL_COUNTS").is_some_and(|v| v == "1"))
}

/// What the last mesh program this thread lowered with the switch on did
/// with its counts ([`REAL_COUNTS`] or why not), and forgets it.
pub fn take_mesh_counts() -> Option<&'static str> {
    OUTCOME.take()
}

/// The bits of `v` where an instruction makes it of a constant alone
/// (`v_mov_b32`, `v_bfrev_b32`).
fn constant_of(p: &Program, v: Value) -> Option<u32> {
    let inst = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find(|i| i.writes.iter().any(|w| w.1 == v))?;
    let Fields::Valu(valu) = &inst.fields else {
        return None;
    };
    let x = match valu.src.first()? {
        Operand::Literal(l) => *l,
        &Operand::Const(c @ 128..=192) => u32::from(c - 128),
        &Operand::Const(c @ 193..=208) => (-(i32::from(c) - 192)) as u32,
        _ => return None,
    };
    match inst.name() {
        "v_mov_b32" => Some(x),
        "v_bfrev_b32" => Some(x.reverse_bits()),
        _ => None,
    }
}

fn note(why: Why) {
    OUTCOME.set(Some(why));
}

impl Lower<'_> {
    /// Finds where the program can set its own counts, and keeps an LDS
    /// dword for them. Before anything asks for the LDS global (its size is
    /// fixed then).
    pub(super) fn plan_mesh_counts(&mut self, order: &[usize]) {
        if self.s.mesh.is_none() || !mesh_real_counts_on() {
            return;
        }
        match self.counts_point(order) {
            Ok((alloc, at, dropped)) => {
                let slot = self.s.lds_dwords;
                self.s.lds_dwords += 1;
                self.counts_plan = Some(CountsPlan {
                    alloc,
                    at,
                    dropped,
                    slot,
                    stored: false,
                    set: false,
                });
            }
            Err(why) => note(why),
        }
    }

    /// The request, the point, and the sending lanes' writes left out.
    #[allow(clippy::type_complexity)]
    fn counts_point(&self, order: &[usize]) -> Result<(Site, (usize, Option<usize>), Vec<Site>), Why> {
        let (p, st) = (self.x.p, self.x.st);
        if self.pairs.is_some() || self.half_meet || self.partial_active.is_some() {
            return Err("console waves meeting on their own");
        }
        if !self.ray_skipped.is_empty() || !self.ray_entries.is_empty() {
            return Err("lifted ray loops");
        }
        if self.s.lds_made() {
            return Err("the LDS laid out before the plan");
        }
        if self.s.lds_dwords + 1 > MESH_LDS_DWORDS.min(HOST_LDS_DWORDS) {
            return Err("no LDS dword left for the counts");
        }
        let live = |b: usize| self.block.get(b).is_some_and(Option::is_some);
        let sends: Vec<Site> = (0..p.blocks.len())
            .filter(|&b| live(b))
            .flat_map(|b| {
                p.blocks[b].insts.iter().enumerate().filter_map(move |(i, inst)| {
                    (inst.name() == "s_sendmsg"
                        && matches!(inst.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ))
                        .then_some((b, i))
                })
            })
            .collect();
        let alloc = match sends[..] {
            [] => return Err("no allocation request"),
            [s] => s,
            _ => return Err("several allocation requests"),
        };
        // A lane stopped at a loop's limit leaves from the abort block, past
        // any point: the others would wait for it at the barrier, and the
        // counts would not dominate that return.
        for &b in order {
            if let LaneExit::Jump(t) = st.exits[b]
                && self.counters.contains_key(&t)
                && self.rpo[t] <= self.rpo[b]
                && !self.exit_caps.values().any(|&(h, _)| h == t)
            {
                return Err("a loop that may leave the program at its limit");
            }
        }
        let once = once_per_thread(st).ok_or("an indirect jump")?;
        let n = st.exits.len();
        let succ = |b: usize| -> Vec<usize> {
            match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                _ => Vec::new(),
            }
        };
        // The blocks reachable from `from` (itself only through a cycle),
        // or from the entry (`None`) without passing `cut`.
        let reach = |from: Option<usize>, cut: Option<usize>| -> Vec<bool> {
            let mut seen = vec![false; n];
            let mut stack = match from {
                Some(f) => succ(f),
                None if cut == Some(0) => Vec::new(),
                None => vec![0],
            };
            while let Some(b) = stack.pop() {
                if b >= n || seen[b] || Some(b) == cut {
                    continue;
                }
                seen[b] = true;
                stack.extend(succ(b));
            }
            seen
        };
        if reach(Some(alloc.0), None)[alloc.0] {
            return Err("the allocation request inside a loop");
        }
        // Every output write: the exports I/O raising saw, and any other
        // export instruction.
        let mut writes: Vec<Site> = self.x.io.exports.iter().map(|e| e.site).collect();
        for b in 0..p.blocks.len() {
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if matches!(inst.fields, Fields::Exp { .. }) && !writes.contains(&(b, i)) {
                    writes.push((b, i));
                }
            }
        }
        // The writes only the sending lanes can make before the point: after
        // the request in its block, or in blocks only it leads to (`after`
        // reaches neither). The console's compilers send one null primitive
        // there from lane 0 when a group has none (GFX10 cannot allocate
        // zero primitives: they ask for one and cull it); the host culls it
        // at the point anyway, so these writes are left out, and only where
        // every primitive among them is a constant with the culling bit.
        let only_sender = |(wb, wi): Site, at: usize| {
            let without_request = reach(None, Some(alloc.0));
            let from_at = reach(Some(at), None);
            wb != at
                && !from_at[wb]
                && (wb == alloc.0 && wi > alloc.1 || wb != alloc.0 && !without_request[wb])
        };
        let culled_constant = |site: Site| {
            let Some(e) = self.x.io.exports.iter().find(|e| e.site == site) else {
                return false;
            };
            match e.target {
                Target::Primitive => {
                    e.values[0].and_then(|v| constant_of(p, v)).is_some_and(|x| x >> 31 == 1)
                }
                // (vertices of the null primitive: nothing draws them)
                Target::Position(_) | Target::Param { .. } | Target::PrimitiveParam { .. } | Target::Null => true,
                _ => false,
            }
        };
        // `at` comes before every write: a write in its block after it, any
        // other only on paths through it, or one of the sending lanes' null
        // primitive left out (returned).
        let before_writes = |b: usize, after: Option<usize>| -> Option<Vec<Site>> {
            let without = reach(None, Some(b));
            let mut dropped = Vec::new();
            for &(wb, wi) in &writes {
                let after_at = if wb == b { after.is_none_or(|a| wi > a) } else { !without[wb] };
                if after_at {
                    continue;
                }
                if after.is_none() && only_sender((wb, wi), b) && culled_constant((wb, wi)) {
                    dropped.push((wb, wi));
                    continue;
                }
                return None;
            }
            // (vertices left out only beside their null primitive)
            let primitive = |site: &Site| {
                self.x.io.exports.iter().any(|e| e.site == *site && e.target == Target::Primitive)
            };
            if !dropped.is_empty() && !dropped.iter().any(primitive) {
                return None;
            }
            Some(dropped)
        };
        // Right after the request where every thread runs its block (a group
        // of one console wave sending from its entry), else the first block
        // after it that every thread passes once and that cannot lead back
        // to it, so that the sending lanes have sent by then.
        let mut candidates = Vec::new();
        if once[alloc.0] {
            candidates.push((alloc.0, Some(alloc.1)));
        }
        candidates.extend(
            order
                .iter()
                .copied()
                .filter(|&b| {
                    b != alloc.0
                        && live(b)
                        && once[b]
                        && self.rpo[b] > self.rpo[alloc.0]
                        && !reach(Some(b), None)[alloc.0]
                })
                .map(|b| (b, None)),
        );
        candidates
            .into_iter()
            .find_map(|(b, after)| before_writes(b, after).map(|d| (alloc, (b, after), d)))
            .ok_or("no point every thread passes between the request and the exports")
    }

    /// Drops the plan where a whole-wave section (found after the plan)
    /// holds the request or the point: their instructions are not lowered one
    /// by one. The LDS dword stays, unused.
    pub(super) fn check_counts_plan(&mut self) {
        let Some(plan) = &self.counts_plan else {
            return;
        };
        let inside = |(b, i): (usize, usize)| {
            self.sections
                .get(&b)
                .is_some_and(|s| s.iter().any(|(&start, sec)| start < i && i < sec.end))
        };
        let at = plan.at.1.map(|i| (plan.at.0, i));
        if inside(plan.alloc) || at.is_some_and(inside) {
            self.counts_plan = None;
            note("a whole-wave section around the request or the point");
        }
    }

    /// Whether the counts are set at the start of IR block `b`.
    pub(super) fn counts_at_start(&mut self, b: usize) {
        if self.counts_plan.as_ref().is_some_and(|p| p.at == (b, None)) {
            self.set_real_counts();
        }
    }

    /// After instruction `i` of block `b`: the request's m0 stored, and the
    /// counts set where the point is right after it.
    pub(super) fn counts_after(&mut self, b: usize, i: usize) {
        let Some(plan) = &self.counts_plan else {
            return;
        };
        let (alloc, slot) = (plan.alloc == (b, i), plan.slot);
        let here = plan.at == (b, Some(i));
        if alloc {
            let m0 = self.x.p.blocks[b].insts[i].read(Reg::S(crate::ir::M0));
            if let Some(m0) = m0.and_then(|v| self.i32_of(v).ok()) {
                let c = self.cur;
                let lds = self.s.lds();
                let at = self.s.m.i32(slot);
                let ptr = self.s.m.element(c, lds, at);
                self.s.m.store(c, ptr, m0);
                if let Some(plan) = self.counts_plan.as_mut() {
                    plan.stored = true;
                }
            }
        }
        if here {
            self.set_real_counts();
        }
    }

    /// Every thread at the point: waits for the group, reads the request's
    /// counts and sets them (the maxima where the request's m0 was not
    /// stored), then culls the primitives up to the count.
    fn set_real_counts(&mut self) {
        let Some(plan) = self.counts_plan.as_mut() else {
            return;
        };
        plan.set = true;
        let (stored, slot) = (plan.stored, plan.slot);
        let mesh = self.s.mesh.expect("mesh");
        let c = self.cur;
        let max_v = self.s.m.i32(mesh.max_vertices);
        let max_p = self.s.m.i32(mesh.max_primitives);
        if !stored {
            note("the allocation request's m0 has no DXIL value");
            self.set_counts_and_cull(c, mesh, max_v, max_p, false);
            return;
        }
        // Thread-group sync and a shared-memory fence.
        let (mode, void) = (self.s.m.i32(1 | 8), self.s.t.void);
        self.s.op(c, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        #[cfg(test)]
        {
            self.group_barriers += 1;
        }
        let lds = self.s.lds();
        let at = self.s.m.i32(slot);
        let ptr = self.s.m.element(c, lds, at);
        let m0 = self.s.m.load(c, ptr);
        let (mask, twelve) = (self.s.m.i32(0xFFF), self.s.m.i32(12));
        let v = self.s.m.bin(c, Bin::And, m0, mask);
        let high = self.s.m.bin(c, Bin::LShr, m0, twelve);
        let p = self.s.m.bin(c, Bin::And, high, mask);
        let clamp = |l: &mut Self, x: V, max: V| {
            let below = l.s.m.cmp(c, pred::IULT, x, max);
            l.s.m.select(c, below, x, max)
        };
        let v = clamp(self, v, max_v);
        let p = clamp(self, p, max_p);
        self.set_counts_and_cull(c, mesh, v, p, true);
        self.mesh_counts = Some((v, p));
        note(REAL_COUNTS);
    }

    /// `SetMeshOutputCounts(v, p)`, then every primitive below `p` starts
    /// culled: lane n culls primitives n, n + lanes, ... The host draws all
    /// it was promised, and one never written has whatever indices its
    /// memory held: long triangles over the whole target, each pixel of
    /// them shaded. With `dynamic` counts each is tested against `p`;
    /// otherwise only those past the declared maximum. The call goes in DXIL
    /// block `at`, the culls where the lowering is.
    pub(super) fn set_counts_and_cull(&mut self, at: usize, mesh: super::super::shader::Mesh, v: V, p: V, dynamic: bool) {
        let threads = self.s.threads.expect("mesh")[0];
        let void = self.s.t.void;
        self.s
            .op(at, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = (dynamic || (pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s
                .op(self.cur, "emitIndices", Attr::NoUnwind, void, 169, &[index, z, z, z]);
            self.end_guarded(at, &[]);
        }
    }

    /// Whether the export at `site` is a sending lane's null primitive left
    /// out ([`CountsPlan::dropped`]).
    pub(super) fn export_dropped(&self, site: Site) -> bool {
        self.counts_plan.as_ref().is_some_and(|p| p.dropped.contains(&site))
    }

    /// Whether a plan's counts were never set (a bug: the module would not
    /// validate).
    pub(super) fn counts_unset(&self) -> bool {
        self.counts_plan.as_ref().is_some_and(|p| !p.set)
    }

    /// The real counts' bound on a mesh export by lane `flat`: `guard` and
    /// `flat` below the vertex (or, for `primitive`, primitive) count.
    pub(super) fn below_real_count(&mut self, guard: Option<V>, flat: V, primitive: bool) -> Option<V> {
        let Some((v, p)) = self.mesh_counts else {
            return guard;
        };
        let c = self.cur;
        let below = self.s.m.cmp(c, pred::IULT, flat, if primitive { p } else { v });
        Some(match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, below),
            None => below,
        })
    }
}
