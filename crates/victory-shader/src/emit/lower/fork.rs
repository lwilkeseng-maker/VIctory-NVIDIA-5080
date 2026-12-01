//! This fork's lowerings beside upstream's, kept apart so `lower.rs` stays
//! under the asset policy's 640 KiB limit after the merge with upstream
//! (2026-11-30): the image size query's switches and forms, the wave64 mask
//! switches, the lifted ray queries' metadata and hit-data reads
//! (`VICTORY_NATIVE_RT`), the hoisting of heap handles out of their loops, and
//! title-memory runs that cross a page (fxceless PR #846).

use super::*;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`zero_mask_on`] and [`entry_copy_on`], for its thread only.
    pub(in crate::emit) static TEST_ZERO_MASK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_RESINFO_MIP_BOUNDS=0`: an image size query at a level past the
/// view's last returns what the host's dimensions query gives (undefined in
/// D3D12; some drivers clamp the level) as before. Otherwise all three sizes
/// are 0 there, as on the console, and the level count stays (views of
/// textures; a UAV's query keeps its one level's sizes).
pub(super) fn resinfo_mip_bounds_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESINFO_MIP_BOUNDS").is_none_or(|v| v != "0"))
}

/// `VICTORY_RESINFO_SHAPE=0`: an image size query reads 1 for each size DXIL
/// leaves out, as before. Otherwise it answers as the console does: the
/// depth of a 1D or 2D image that is not an array is 0, a 1D array reports
/// its layers in both the second and the third size, and a cube 6 faces.
pub(super) fn resinfo_shape_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESINFO_SHAPE").is_none_or(|v| v != "0"))
}

/// `VICTORY_RESINFO_MSAA=0`: a program that asks the size of a multisampled
/// image (MIMG dimensions 6 and 7) is refused, as before. Otherwise the
/// query reads the view as a 2D multisampled texture (or array of them):
/// its sizes and one level. Other accesses to such views stay refused.
pub(super) fn resinfo_msaa_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESINFO_MSAA").is_none_or(|v| v != "0"))
}

/// The four results of an image size query (`image_get_resinfo`) of a view of
/// DXIL resource kind `kind` from the host's `dimensions` (width, height,
/// depth or layers, levels): with `console_shape` the sizes DXIL leaves out
/// read as on the console ([`resinfo_shape_on`]), else 1. With
/// `mip_to_check`, all three sizes are 0 for a level at or past the count.
/// A multisampled view (kinds 3 and 8) has one level.
pub(in crate::emit) fn resinfo_sizes(
    m: &mut super::super::bitcode::Module,
    block: usize,
    kind: u32,
    dimensions: [V; 4],
    mip_to_check: Option<V>,
    console_shape: bool,
) -> [V; 4] {
    let [width, height, depth, levels] = dimensions;
    let zero = m.i32(0);
    let one = m.i32(1);
    let missing = if console_shape { zero } else { one };
    let mut sizes = match kind {
        1 => [width, one, missing],
        2 | 3 => [width, height, missing],
        5 if console_shape => [width, height, m.i32(6)],
        6 if console_shape => [width, height, height],
        5 | 6 => [width, height, one],
        _ => [width, height, depth],
    };
    if let Some(mip) = mip_to_check {
        let exists = m.cmp(block, pred::IULT, mip, levels);
        for size in &mut sizes {
            *size = m.select(block, exists, *size, zero);
        }
    }
    // (DXIL's fourth result of a multisampled view is its sample count.)
    let levels = if matches!(kind, 3 | 8) { one } else { levels };
    [sizes[0], sizes[1], sizes[2], levels]
}

/// `VICTORY_RESINFO_D16=0`: a d16 image size query writes one register per
/// size asked for, as before, past the registers the instruction has.
/// Otherwise the sizes are packed as the console packs them, two 16-bit
/// halves per register, low half first.
pub(super) fn resinfo_d16_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESINFO_D16").is_none_or(|v| v != "0"))
}

/// `components` (integers) packed two per dword, low half first: a d16 image
/// size query's registers ([`resinfo_d16_on`]). An odd last one leaves its
/// upper half 0.
pub(in crate::emit) fn packed_resinfo(
    m: &mut super::super::bitcode::Module,
    block: usize,
    components: &[V],
) -> Vec<V> {
    let mask = m.i32(0xFFFF);
    let shift = m.i32(16);
    components
        .chunks(2)
        .map(|pair| {
            let low = m.bin(block, Bin::And, pair[0], mask);
            match pair.get(1) {
                Some(&high) => {
                    let high = m.bin(block, Bin::Shl, high, shift);
                    m.bin(block, Bin::Or, low, high)
                }
                None => low,
            }
        })
        .collect()
}

/// `VICTORY_WAVE_ZERO_MASK=0`: a lane mask that is identically empty, read as data in a block
/// not every lane of a console wave runs, is balloted and exchanged (so refused) as before.
/// Otherwise both its dwords are 0 with no ballot: no lane contributes a bit to it.
pub(super) fn zero_mask_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ZERO_MASK.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_ZERO_MASK").is_none_or(|v| v != "0"))
}

/// `VICTORY_WAVE_ENTRY_COPY=0`: a scalar copy of an entry-block lane mask, read as data in a
/// block not every lane runs, is refused as before ([`Lower::entry_mask_copied_by`]).
pub(super) fn entry_copy_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ZERO_MASK.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_ENTRY_COPY").is_none_or(|v| v != "0"))
}

impl Lower<'_> {
    /// The values of a replaced BVH metadata load (`meta`, `n` dwords) from ray query `rq`
    /// in `block`; a leaf load with `leaf` (hit data, its region, the leaf byte).
    pub(super) fn meta_vals(
        &mut self,
        block: usize,
        rq: V,
        candidate: bool,
        meta: super::super::rayquery_lift::RayMetaLoad,
        n: usize,
        leaf: Option<(V, V, V)>,
    ) -> Vec<V> {
        match (meta.kind, leaf) {
            (super::super::rayquery_lift::RayMetaKind::LeafDword { imm, .. }, Some((hit, region, at))) => {
                super::super::rayquery_lift::emit_leaf_load(&mut self.s, block, rq, candidate, hit, region, at, imm, n, false)
            }
            (super::super::rayquery_lift::RayMetaKind::InstanceWord, Some((hit, region, at))) => {
                super::super::rayquery_lift::emit_leaf_load(&mut self.s, block, rq, candidate, hit, region, at, 0, n, true)
            }
            (kind, _) => super::super::rayquery_lift::emit_ray_meta_load(&mut self.s, block, rq, candidate, kind, n),
        }
    }

    /// The byte of the instance table in the host's hit data of the top level that lifted
    /// ray query `group` traces (`0xFFFF_FFFF`: none): a host word for the view the
    /// structure's descriptor was loaded from, as [`Self::view_address`] takes them.
    pub(super) fn tlas_hit_region(&mut self, group: usize) -> V {
        use super::super::shader::USER_TLAS_HITDATA;
        let none = self.s.m.i32(u32::MAX);
        let Some(&site) = self.ray_tlas_site.get(&group) else {
            return none;
        };
        let Some(a) = self.scalar.get(&site).copied() else {
            return none;
        };
        let Some(rp) = self.x.native.layout.get(a.param).copied() else {
            return none;
        };
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return none;
        }
        self.host_word(RootType::Other(USER_TLAS_HITDATA), rp.slot, a.offset / 4)
    }

    pub(super) fn dominates(&self, a: usize, mut b: usize) -> bool {
        let Some(idom) = self.idom.as_ref() else {
            return false;
        };
        if idom.get(a).copied().unwrap_or(usize::MAX) == usize::MAX
            || idom.get(b).copied().unwrap_or(usize::MAX) == usize::MAX
        {
            return false;
        }
        while b != a {
            let p = idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
        true
    }

    pub(super) fn can_hoist_heap_index(&self, load: Site) -> bool {
        if !self.scalar.contains_key(&load) {
            return false;
        }
        let Some(li) = self
            .x
            .p
            .blocks
            .get(load.0)
            .and_then(|b| b.insts.get(load.1))
        else {
            return false;
        };
        let Fields::Smem {
            base: Operand::Scalar { code, .. },
            soffset,
            ..
        } = &li.fields
        else {
            return false;
        };
        let val_ready = |v: Value| -> bool {
            if self.cand_inputs.contains_key(&v) {
                return false;
            }
            if self.params.contains_key(&v) {
                return true;
            }
            match self.vals.get(&v) {
                Some(Val::I32(V::Const(_)) | Val::Bit(V::Const(_))) => true,
                Some(Val::I32(_) | Val::Bit(_)) => self.def_block.get(&v).is_none_or(|&db| {
                    !self.ray_entries.contains(&db)
                        && !self.ray_skipped.contains(&db)
                        && self.dominates(db, load.0)
                }),
                _ => false,
            }
        };
        let Some(base_v) = li.read(Reg::S(*code)) else {
            return false;
        };
        if !val_ready(base_v) {
            return false;
        }
        match *soffset {
            Operand::Scalar { code: NULL, .. } | Operand::Literal(_) => true,
            Operand::Const(253) => li.read(Reg::Scc).is_some_and(val_ready),
            Operand::Const(_) => true,
            Operand::Scalar { code, .. } => li.read(Reg::S(code)).is_some_and(val_ready),
            Operand::Vector { reg, .. } => li.read(Reg::V(reg)).is_some_and(val_ready),
            _ => false,
        }
    }

    /// Up to four consecutive dwords of title memory from the 40-bit address `lo`, `hi`, each
    /// `transfer(handle, byte, dwords)` call reading or writing a run of them in one copy. The
    /// directory maps each 64 KiB page on its own, so a run that crosses a page's end looks up
    /// the next page for its rest (one constant-masked access on each page); a run inside one
    /// page is one access. Results come back per dword, joined. `guard` and `store` are
    /// [`Lower::memory`]'s (fxceless PR #846, gomeaw).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn memory_transfer(
        &mut self,
        lo: V,
        hi: V,
        guard: Option<V>,
        store: bool,
        count: u8,
        mut transfer: impl FnMut(&mut Self, V, V, std::ops::Range<u8>) -> Vec<V>,
    ) -> Vec<V> {
        let (handle, byte) = self.memory(lo, hi, guard, store);
        if count == 1 {
            return transfer(self, handle, byte, 0..count);
        }
        let head = self.cur;
        let page_mask = self.s.m.i32(0xFFFF);
        let within = self.s.m.bin(head, Bin::And, lo, page_mask);
        let limit = self.s.m.i32(0x10000 - 4 * u32::from(count));
        let fits = self.s.m.cmp(head, pred::IULE, within, limit);
        let (whole, split, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(fits, whole, split));
        self.cur = whole;
        let values = transfer(self, handle, byte, 0..count);
        let whole_end = self.cur;
        self.s.m.terminate(whole_end, Term::Br(join));
        let mut incoming: Vec<Vec<(V, usize)>> = values.into_iter().map(|v| vec![(v, whole_end)]).collect();
        self.cur = split;
        // The last dword lies in the next page: look up that page's start
        // (with the carry when the low word wraps).
        let (end_lo, end_hi) = self.address_plus(lo, hi, 4 * i32::from(count - 1));
        let page_base = self.s.m.i32(!0xFFFF);
        let next_lo = self.s.m.bin(self.cur, Bin::And, end_lo, page_base);
        let (next_handle, next_byte) = self.memory(next_lo, end_hi, guard, store);
        // A component mask is constant: one case per dword the next page
        // starts at.
        for first in (1..count).rev() {
            let rest = if first > 1 {
                let (case, rest) = (self.s.m.new_block(), self.s.m.new_block());
                let boundary = self.s.m.i32(0x10000 - 4 * u32::from(first));
                let here = self.s.m.cmp(self.cur, pred::IULE, within, boundary);
                self.s.m.terminate(self.cur, Term::CondBr(here, case, rest));
                self.cur = case;
                Some(rest)
            } else {
                None
            };
            let mut values = transfer(self, handle, byte, 0..first);
            values.extend(transfer(self, next_handle, next_byte, first..count));
            let end = self.cur;
            for (edges, value) in incoming.iter_mut().zip(values) {
                edges.push((value, end));
            }
            self.s.m.terminate(end, Term::Br(join));
            if let Some(rest) = rest {
                self.cur = rest;
            }
        }
        self.cur = join;
        let i32t = self.s.t.i32;
        incoming
            .into_iter()
            .map(|edges| {
                let phi = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi, edges);
                phi
            })
            .collect()
    }

    /// `count` dwords of a raw view from `byte`, as integers.
    pub(super) fn memory_load_words(&mut self, handle: V, byte: V, count: u8) -> Vec<V> {
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let (mask, align) = (self.s.m.i8((1u8 << count) - 1), self.s.m.i32(4));
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[handle, byte, iu, mask, align],
        );
        (0..count)
            .map(|k| {
                let x = self.s.m.extract(c, r, u32::from(k));
                self.as_int(x)
            })
            .collect()
    }
}

impl<'a> Lower<'a> {
    /// [`Lower::inst`] of a load of BVH metadata a lifted ray query replaces
    /// (`ray_meta_loads`): its values from the ray query (or its opaque pass,
    /// or the host's hit data).
    pub(super) fn ray_meta_inst(&mut self, b: usize, i: usize, meta: super::super::rayquery_lift::RayMetaLoad) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let guard = self.guard(b, i).map_err(|w| unsupported(offset, w))?;
        let rq = self.ray_queries[meta.loop_idx];
        // A load from the committed leaf: its byte, the hit data and where the
        // top level's instance table sits in it.
        let leaf = match meta.kind {
            super::super::rayquery_lift::RayMetaKind::InstanceWord => {
                let region = self.tlas_hit_region(meta.loop_idx);
                let hit = self.s.root_uav_handle(super::super::shader::SLOT_HITDATA);
                Some((hit, region, self.s.m.i32(0)))
            }
            super::super::rayquery_lift::RayMetaKind::LeafDword { addr, .. } => {
                let at = self.i32_of(addr).map_err(|w| unsupported(offset, w))?;
                let region = self.tlas_hit_region(meta.loop_idx);
                let hit = self.s.root_uav_handle(super::super::shader::SLOT_HITDATA);
                Some((hit, region, at))
            }
            _ => None,
        };
        let vals = if !meta.candidate
            && meta.kind != super::super::rayquery_lift::RayMetaKind::BlasBaseZero
            && let Some(q1) = self.ray_queries_opaque[meta.loop_idx]
        {
            let i32t = self.s.t.i32;
            let n = inst.writes.len();
            let orig = self.cur;
            let b_q2 = self.s.m.new_block();
            let b_q1_check = self.s.m.new_block();
            let b_q1 = self.s.m.new_block();
            let b_join = self.s.m.new_block();
            let mut zero_edge: Option<usize> = None;
            let check_blk = if let Some(g) = guard {
                let b_check = self.s.m.new_block();
                self.s.m.terminate(orig, Term::CondBr(g, b_check, b_join));
                zero_edge = Some(orig);
                b_check
            } else {
                orig
            };
            let one = self.s.m.i32(1);
            let s2 = self.s.ray_query_state_i32(
                check_blk,
                super::super::shader::rq_op::COMMITTED_STATUS,
                rq,
            );
            let use_q2 = self.s.m.cmp(check_blk, pred::EQ, s2, one);
            self.s
                .m
                .terminate(check_blk, Term::CondBr(use_q2, b_q2, b_q1_check));

            let v2 = self.meta_vals(b_q2, rq, false, meta, n, leaf);
            self.s.m.terminate(b_q2, Term::Br(b_join));

            let s1 = self.s.ray_query_state_i32(
                b_q1_check,
                super::super::shader::rq_op::COMMITTED_STATUS,
                q1,
            );
            let use_q1 = self.s.m.cmp(b_q1_check, pred::EQ, s1, one);
            self.s
                .m
                .terminate(b_q1_check, Term::CondBr(use_q1, b_q1, b_join));

            let v1 = self.meta_vals(b_q1, q1, false, meta, n, leaf);
            self.s.m.terminate(b_q1, Term::Br(b_join));

            let zero = self.s.m.i32(0);
            let mut merged = Vec::with_capacity(n);
            for k in 0..n {
                let phi = self.s.m.phi(b_join, i32t);
                let mut inc = vec![(v2[k], b_q2), (v1[k], b_q1), (zero, b_q1_check)];
                if let Some(ze) = zero_edge {
                    inc.push((zero, ze));
                }
                self.s.m.set_phi(phi, inc);
                merged.push(phi);
            }
            self.cur = b_join;
            merged
        } else {
            let c = self.cur;
            self.meta_vals(c, rq, meta.candidate, meta, inst.writes.len(), leaf)
        };
        for (&(reg, _), x) in inst.writes.iter().zip(vals) {
            self.write(inst, reg, x, guard);
        }
        Ok(())
    }

    /// A lifted ray loop at its entry block `b` (in `run`): the ray query emitted
    /// in its place, its outputs noted, and an any-hit loop's pending part kept
    /// for its tail (`pending_anyhits`, by `idx`).
    pub(super) fn lift_ray_loop(
        &mut self,
        b: usize,
        rl: &super::super::rayquery_lift::RayLoop,
        idx: usize,
        q2_flags: u32,
        q1_flags: u32,
        pending_anyhits: &mut HashMap<usize, super::super::rayquery_lift::PendingAnyHit>,
    ) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b].offset;
            let resolve_ray_input =
                |this: &mut Self, inp: super::super::rayquery_lift::RayInput| -> Result<V, Stop> {
                    match inp {
                        super::super::rayquery_lift::RayInput::Const(k) => Ok(this.s.m.i32(k)),
                        super::super::rayquery_lift::RayInput::Val(v)
                        | super::super::rayquery_lift::RayInput::ShiftedMask(v) => {
                            this.i32_of(v).map_err(|w| unsupported(offset, w))
                        }
                    }
                };
            let tlas_src = Source::Loaded {
                load: rl.tlas_load,
                first: 0,
            };
            let tlas = self
                .handle(rl.tlas_load, &tlas_src, false, (16, 0))
                .map_err(|w| unsupported(offset, w))?;
            let active_ray = if let Some(mask_val) = rl.active_ray_mask {
                match self.x.st.masks.get(&mask_val).copied() {
                    Some(bm) if bm != Bool::TRUE => {
                        Some(self.boolean(bm, self.cur).map_err(|w| unsupported(offset, w))?)
                    }
                    _ => None,
                }
            } else {
                None
            };
            let origin = [
                resolve_ray_input(self, rl.origin[0])?,
                resolve_ray_input(self, rl.origin[1])?,
                resolve_ray_input(self, rl.origin[2])?,
            ];
            let t_min = match rl.t_min {
                Some(inp) => Some(resolve_ray_input(self, inp)?),
                None => None,
            };
            let dir = [
                resolve_ray_input(self, rl.dir[0])?,
                resolve_ray_input(self, rl.dir[1])?,
                resolve_ray_input(self, rl.dir[2])?,
            ];
            let t_max = resolve_ray_input(self, rl.t_max)?;
            let instance_mask = match rl.instance_mask {
                super::super::rayquery_lift::RayInput::Const(_) => None,
                super::super::rayquery_lift::RayInput::Val(v)
                | super::super::rayquery_lift::RayInput::ShiftedMask(v) => {
                    Some(self.i32_of(v).map_err(|w| unsupported(offset, w))?)
                }
            };
            let ray_flags = match rl.ray_flags {
                super::super::rayquery_lift::RayInput::Const(_) => None,
                super::super::rayquery_lift::RayInput::Val(v)
                | super::super::rayquery_lift::RayInput::ShiftedMask(v) => {
                    Some(self.i32_of(v).map_err(|w| unsupported(offset, w))?)
                }
            };
            let init_min_front_t = match rl.kind {
                super::super::rayquery_lift::RayLoopKind::FrontBackTrack { init_min_front_t } => {
                    Some(resolve_ray_input(self, init_min_front_t)?)
                }
                _ => None,
            };
            let mut anyhit_inits = Vec::new();
            let mut anyhit_entry_dxil = None;
            let mut fallbacks = HashMap::new();
            if let super::super::rayquery_lift::RayLoopKind::AnyHit(ah) = &rl.kind {
                for sv in &ah.state_vars {
                    anyhit_inits.push(resolve_ray_input(self, sv.init)?);
                }
                anyhit_entry_dxil = Some(self.block[ah.entry_block].expect("anyhit entry"));
                for &(_, ci) in &ah.inputs {
                    if let Some(pre) = ci.pre_value()
                        && !fallbacks.contains_key(&pre)
                        && let Ok(v) = self.i32_of(pre)
                    {
                        fallbacks.insert(pre, v);
                    }
                }
            }
            for out in &rl.outputs {
                if let Some(fb) = out.fallback
                    && !fallbacks.contains_key(&fb)
                    && let Ok(v) = self.i32_of(fb)
                {
                    fallbacks.insert(fb, v);
                }
                if let super::super::rayquery_lift::RayOutput::CopyOf(pre) = out.output
                    && !fallbacks.contains_key(&pre)
                    && let Ok(v) = self.i32_of(pre)
                {
                    fallbacks.insert(pre, v);
                }
            }
            let inputs = super::super::rayquery_lift::ResolvedRayInputs {
                rq: self.ray_queries[rl.rq_group],
                rq_opaque: self.ray_queries_opaque[rl.rq_group],
                tlas,
                active_ray,
                origin,
                t_min,
                dir,
                t_max,
                instance_mask,
                ray_flags,
                group_const_flags: q2_flags,
                group_opaque_const_flags: q1_flags,
                init_min_front_t,
                anyhit_inits,
                anyhit_entry_dxil,
                fallbacks,
            };
            let exit_dxil = self.block[rl.exit_block].expect("lifted ray loop exit");
            let emitted = super::super::rayquery_lift::emit_ray_loop(
                &mut self.s,
                self.cur,
                exit_dxil,
                rl,
                &inputs,
            );
            for (val, dxil_v) in emitted.outs {
                self.vals.insert(val, Val::I32(dxil_v));
            }
            self.tail[rl.exit_pred] = Some(emitted.tail);
            if let super::super::rayquery_lift::RayLoopKind::AnyHit(ah) = &rl.kind
                && let Some(pending) = emitted.pending_anyhit
            {
                let rq = self.ray_queries[rl.rq_group];
                for &(val_id, ci) in &ah.inputs {
                    if matches!(
                        ci,
                        super::super::rayquery_lift::CandidateInput::RayT
                            | super::super::rayquery_lift::CandidateInput::Bary(_)
                            | super::super::rayquery_lift::CandidateInput::FrontFace
                    ) {
                        self.cand_inputs.insert(val_id, (rq, ci));
                    }
                }
                for &(atom_v, const_b) in &ah.const_lane_atoms {
                    let bv = self.s.m.bool(const_b);
                    self.lane_bits.insert(atom_v, bv);
                }
                self.tail[ah.opacity_block] = Some(pending.anyhit_bridge_blk);
                pending_anyhits.insert(idx, pending);
            }
        Ok(())
    }

    /// The tail block `b` of a lifted any-hit loop (in `run`): its accept
    /// test ends the block, and the loop's state joins are filled.
    pub(super) fn close_any_hit(
        &mut self,
        b: usize,
        rl: &super::super::rayquery_lift::RayLoop,
        pending: super::super::rayquery_lift::PendingAnyHit,
    ) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b].offset;
        let super::super::rayquery_lift::RayLoopKind::AnyHit(ah) = &rl.kind
        else {
            unreachable!()
        };
        let mut accept = match self.x.st.masks.get(&ah.accept_mask).copied() {
            Some(bm) => self.boolean(bm, self.cur).map_err(|w| unsupported(offset, w))?,
            None => self
                .lane_bits
                .get(&ah.accept_mask)
                .copied()
                .ok_or_else(|| unsupported(offset, "any-hit accept mask"))?,
        };
        if ah.accept_invert {
            let t = self.s.m.bool(true);
            accept = self.s.m.bin(self.cur, Bin::Xor, accept, t);
        }
        let mut next_vals = Vec::with_capacity(ah.state_vars.len());
        for sv in &ah.state_vars {
            next_vals.push(self.i32_of(sv.next).map_err(|w| unsupported(offset, w))?);
        }
        let tail_blk = self.cur;
        self.s
            .m
            .terminate(tail_blk, Term::CondBr(accept, pending.do_commit_blk, pending.latch_blk));
        for k in 0..ah.state_vars.len() {
            let back_val = if let Some(cb) = pending.cand_check_blk {
                self.s.m.set_phi(
                    pending.latch_phis[k],
                    vec![
                        (pending.state_phis[k], cb),
                        (next_vals[k], tail_blk),
                        (next_vals[k], pending.do_commit_blk),
                    ],
                );
                pending.latch_phis[k]
            } else {
                next_vals[k]
            };
            self.s.m.set_phi(
                pending.state_phis[k],
                vec![
                    (pending.init_vals[k], pending.start_blk),
                    (back_val, pending.latch_blk),
                ],
            );
        }
        Ok(())
    }
}
