//! A measurement (`VICTORY_CLWB_SITES`, off without it): where and how much the title writes its
//! CPU caches back to memory, for the graphics processor to read.
//!
//! The console's cached graphics memory is not kept coherent with the CPU's caches: the title
//! writes lines back itself (`clwb`, `clflushopt`, `clflush`) before the graphics processor reads
//! them, a line a pass in loops like `top: clwb [base]; add base, 0x40; cmp base, limit; jbe top`.
//! A CPU with these instructions runs them without a word to us, so the places are replaced at
//! load by `ud2` (`0f 0b`, the instruction's first two bytes), and the exception it raises is
//! taken here ([`emulate`], from the crash handler's illegal-instruction path): the range the loop
//! (or the one instruction) covers is told to the GPU side (`victory_gpu::title_memory_written_back`,
//! which counts it per place and frame against the guarded blocks), and the loop is stepped over
//! whole as `crash.rs` does on CPUs without `clwb` (nothing to write back on the PC).
//!
//! `VICTORY_CLWB_HOOK=1` (off by default; release builds too) changes the loops into a jump to
//! code of ours instead (`clwb_hook`): no exception, one call of `hooked` a loop, which tells
//! the GPU side as the `ud2` path does. With both switches the loops are hooked and the single
//! instructions of `=all` get `ud2`; the measurement is the same.
//!
//! `VICTORY_CLWB_SITES=1` replaces the loops alone: their shape (the `jbe` back to the first byte)
//! says the bytes are an instruction. `VICTORY_CLWB_SITES=all` also replaces single instructions
//! that are not in a call's, jump's or `mov`'s 4 or 8 bytes just before; this is a guess from the
//! bytes alone. Every place found is logged, replaced or not. The game's `.text` (the dump here) has
//! eight `clwb` loops (at +0x4e4b680, +0x4ecc84a, +0x50f75f5 and five in one function from
//! +0x532f1b0) and no `clflush`: its three `0f ae /7` byte runs are the offsets of `call rel32`s,
//! which neither switch replaces.

use crate::crash::{Flush, clwb_loop_end, cmp_flags, flush_len, flush_loop, flush_prefixes};

/// Which places are replaced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Which {
    /// Write-back loops.
    Loops,
    /// Loops, and single instructions that look like ones.
    All,
}

/// What `VICTORY_CLWB_SITES` asks for: `1` the loops, `all` every place; `None` off.
fn which_asked(value: Option<&str>) -> Option<Which> {
    match value?.trim() {
        "1" => Some(Which::Loops),
        "all" => Some(Which::All),
        _ => None,
    }
}

/// A write-back instruction found in code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Found {
    /// From the start of the code looked at.
    pub(crate) offset: usize,
    pub(crate) kind: Flush,
    /// The instruction's bytes.
    pub(crate) len: usize,
    /// Whether it begins a write-back loop ([`flush_loop`]).
    pub(crate) looped: bool,
    /// Whether it is to be replaced.
    pub(crate) patched: bool,
}

/// Every `clwb`, `clflushopt` and `clflush` with a memory operand in `code`, by the bytes
/// (`[66] [rex] 0f ae` with ModRM `/6` or `/7` and no register operand); those `which` asks for
/// are marked to be replaced.
pub(crate) fn find(code: &[u8], which: Which) -> Vec<Found> {
    let mut found = Vec::new();
    let mut i = 0;
    while i + 2 < code.len() {
        if code[i] != 0x0f || code[i + 1] != 0xae {
            i += 1;
            continue;
        }
        let mut at = i;
        if at > 0 && code[at - 1] & 0xf0 == 0x40 {
            at -= 1;
        }
        if at > 0 && code[at - 1] == 0x66 {
            at -= 1;
        }
        i += 2;
        let Some((kind, len)) = flush_len(&code[at..]) else {
            continue;
        };
        let looped = flush_loop(&code[at..]).is_some_and(|pass| pass.kind == kind);
        let patched = looped || which == Which::All && !inside_other(code, at);
        found.push(Found { offset: at, kind, len, looped, patched });
    }
    found
}

/// Whether the bytes at `at` may lie inside another instruction's 4 or 8 bytes of address or
/// constant: a `call`, `jmp` or `jcc` with `rel32`, or a `mov` of a constant to a register, in the
/// bytes just before. (Not every such case: a guess for single instructions.)
fn inside_other(code: &[u8], at: usize) -> bool {
    let byte = |back: usize| at.checked_sub(back).map(|i| code[i]);
    (1..=4).any(|k| {
        matches!(byte(k), Some(0xe8 | 0xe9 | 0xb8..=0xbf))
            || byte(k + 1) == Some(0x0f) && matches!(byte(k), Some(0x80..=0x8f))
    }) || (5..=8).any(|k| matches!(byte(k), Some(0xb8..=0xbf)) && matches!(byte(k + 1), Some(0x48..=0x4f)))
}

/// The original bytes kept per place: the longest loop is 14, the longest instruction 10.
const KEPT: usize = 16;

/// A replaced place: its address, its offset in the image, and its original bytes (padded with
/// `int3`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Site {
    pub(crate) at: usize,
    pub(crate) rva: usize,
    pub(crate) kind: Flush,
    pub(crate) bytes: [u8; KEPT],
}

/// The places of `found` to replace in `code` (at address `address`, offset `rva` in its image),
/// with their original bytes.
pub(crate) fn sites_of(code: &[u8], address: usize, rva: usize, found: &[Found]) -> Vec<Site> {
    found
        .iter()
        .filter(|f| f.patched)
        .map(|f| {
            let mut bytes = [0xcc; KEPT];
            let there = &code[f.offset..code.len().min(f.offset + KEPT)];
            bytes[..there.len()].copy_from_slice(there);
            Site { at: address + f.offset, rva: rva + f.offset, kind: f.kind, bytes }
        })
        .collect()
}

/// `ud2`.
const UD2: [u8; 2] = [0x0f, 0x0b];

/// Puts `ud2` over the first two bytes at `at` in `code`: what was there; `None` if they do not
/// fit or are `ud2` already.
pub(crate) fn put_ud2(code: &mut [u8], at: usize) -> Option<[u8; 2]> {
    let place = code.get_mut(at..at.checked_add(2)?)?;
    let was = [place[0], place[1]];
    if was == UD2 {
        return None;
    }
    place.copy_from_slice(&UD2);
    Some(was)
}

/// Puts `was` back over a `ud2` at `at`: whether it did.
#[cfg(test)]
pub(crate) fn take_ud2(code: &mut [u8], at: usize, was: [u8; 2]) -> bool {
    match code.get_mut(at..at.saturating_add(2)) {
        Some(place) if place == UD2 => {
            place.copy_from_slice(&was);
            true
        }
        _ => false,
    }
}

/// The replaced places, by address.
pub(crate) struct Table(Vec<Site>);

impl Table {
    pub(crate) fn new(mut sites: Vec<Site>) -> Table {
        sites.sort_unstable_by_key(|s| s.at);
        sites.dedup_by_key(|s| s.at);
        Table(sites)
    }

    pub(crate) fn get(&self, at: usize) -> Option<&Site> {
        self.0.binary_search_by_key(&at, |s| s.at).ok().map(|i| &self.0[i])
    }
}

/// The address a [`Flush`] at the start of `code` names, with the general registers `regs` (in
/// the order instructions number them) and `next` the address of the instruction after it.
pub(crate) fn operand_address(code: &[u8], regs: &[u64; 16], next: u64) -> Option<u64> {
    flush_len(code)?;
    let (_, rex, at) = flush_prefixes(code)?;
    let modrm = *code.get(at + 2)?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    let (b, x) = ((rex & 1) << 3, (rex & 2) << 2);
    let mut i = at + 3;
    let disp32 = |i: usize| -> Option<u64> {
        Some(i64::from(i32::from_le_bytes(code.get(i..i + 4)?.try_into().ok()?)) as u64)
    };
    let mut address = if rm == 4 {
        let sib = *code.get(i)?;
        i += 1;
        let (scale, index, base) = (sib >> 6, (sib >> 3) & 7 | x, sib & 7);
        let mut a = if base == 5 && mode == 0 {
            let d = disp32(i)?;
            i += 4;
            d
        } else {
            regs[usize::from(base | b)]
        };
        if index != 4 {
            a = a.wrapping_add(regs[usize::from(index)] << scale);
        }
        a
    } else if rm == 5 && mode == 0 {
        return Some(next.wrapping_add(disp32(i)?));
    } else {
        regs[usize::from(rm | b)]
    };
    match mode {
        1 => address = address.wrapping_add(i64::from(*code.get(i)? as i8) as u64),
        2 => address = address.wrapping_add(disp32(i)?),
        _ => {}
    }
    Some(address)
}

/// What a replaced place does with the registers `regs`: the range it writes back, the bytes to
/// step over, and for a loop the register it leaves past its limit (number, value) and the flags
/// its last `cmp` leaves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Step {
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) skip: usize,
    pub(crate) ends: Option<(u8, u64, u32)>,
}

/// [`Step`] for `site`. A loop is done whole, as its last pass leaves it; one that would run past
/// the end of the address space is one instruction (the CPU runs the rest, and comes back here).
pub(crate) fn step(site: &Site, regs: &[u64; 16]) -> Option<Step> {
    if let Some(pass) = flush_loop(&site.bytes)
        && pass.kind == site.kind
    {
        let (base, limit) = (regs[usize::from(pass.base)], regs[usize::from(pass.limit)]);
        if let Some(end) = clwb_loop_end(base, limit) {
            // Lines at base, base + 64, ...: one each, from the line `base` is in.
            return Some(Step {
                start: base & !63,
                len: end - base,
                skip: pass.len,
                ends: Some((pass.base, end, cmp_flags(end, limit))),
            });
        }
    }
    let (_, len) = flush_len(&site.bytes)?;
    let address = operand_address(&site.bytes, regs, site.at as u64 + len as u64)?;
    Some(Step { start: address & !63, len: 64, skip: len, ends: None })
}

/// Whether `VICTORY_CLWB_HOOK` asks for the loops to be hooked (`1`).
fn hook_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// What `apply_asked` did: places replaced by `ud2`, loops hooked.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Applied {
    pub trapped: usize,
    pub hooked: usize,
}

#[cfg(windows)]
mod run {
    use super::{Applied, Table, UD2, Which, find, hook_asked, sites_of, step, which_asked};
    #[cfg(test)]
    use super::Site;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

    /// Told of each range written back: the place's offset in the image, the range's start, its
    /// bytes (0 once per place at load, before the title runs: the place is there).
    pub type Report = fn(usize, usize, usize);

    static TABLE: OnceLock<Table> = OnceLock::new();
    static REPORT: OnceLock<Report> = OnceLock::new();

    /// What a hooked loop calls once it has run (`clwb_hook`): the place's offset in the image,
    /// the loop's base at its start and at its end. The lines written back are those from the one
    /// `first` is in, one a pass, as [`super::step`] counts them; a loop that wrapped around the
    /// end of the address space is not told.
    pub(crate) extern "system" fn hooked(site: usize, first: u64, last: u64) {
        if last > first
            && let Some(report) = REPORT.get()
        {
            report(site, (first & !63) as usize, (last - first) as usize);
        }
    }

    /// In the executable `sections` (offset, bytes) of the image mapped at `base`: hooks the
    /// title's write-back loops if `VICTORY_CLWB_HOOK=1` asks for it (`clwb_hook`), and replaces
    /// write-backs by `ud2` if `VICTORY_CLWB_SITES` does (`measure`: whether it is heeded, in
    /// diagnostics builds; with both, the loops are hooked). `report` is told of every range
    /// they write back from then on.
    ///
    /// # Safety
    /// The image stays mapped, its sections are as given, and no thread runs its code yet.
    pub unsafe fn apply_asked(base: usize, sections: &[(usize, usize)], report: Report, measure: bool) -> Applied {
        let which = if measure { which_asked(std::env::var("VICTORY_CLWB_SITES").ok().as_deref()) } else { None };
        let hook = hook_asked(std::env::var("VICTORY_CLWB_HOOK").ok().as_deref());
        if which.is_none() && !hook {
            return Applied::default();
        }
        let report = *REPORT.get_or_init(|| report);
        let mut sites = Vec::new();
        let mut hooked = Vec::new();
        let mut room: crate::clwb_hook::Room = None;
        for &(rva, size) in sections {
            // SAFETY: a section of the mapped image, readable code (by the caller).
            let code = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, size) };
            let mut found = find(code, which.unwrap_or(Which::Loops));
            for f in found.iter().take(256) {
                tracing::info!(
                    rva = format_args!("{:#x}", rva + f.offset),
                    kind = f.kind.name(),
                    looped = f.looped,
                    replaced = f.patched,
                    len = f.len,
                    bytes = format_args!("{:02x?}", &code[f.offset..code.len().min(f.offset + 14)]),
                    "a write-back of the title's found (VICTORY_CLWB_SITES, VICTORY_CLWB_HOOK)"
                );
            }
            if hook {
                for f in found.iter_mut().filter(|f| f.patched && f.looped) {
                    let (at, site) = (base + rva + f.offset, rva + f.offset);
                    // SAFETY: by the caller: a loop found whole in mapped code that nothing runs.
                    if unsafe { crate::clwb_hook::hook(at, site, self::hooked as extern "system" fn(usize, u64, u64) as usize, &mut room) } {
                        hooked.push(site);
                        f.patched = false;
                    } else {
                        tracing::warn!(rva = format_args!("{site:#x}"), "a write-back loop could not be hooked (VICTORY_CLWB_HOOK)");
                    }
                }
            }
            if which.is_some() {
                sites.extend(sites_of(code, base + rva, rva, &found));
            }
        }
        // SAFETY: by the caller: places in mapped code that nothing runs yet.
        sites.retain(|site| unsafe { write_ud2(site.at) });
        let trapped = sites.len();
        let table = TABLE.get_or_init(|| Table::new(sites));
        for &site in table.0.iter().map(|s| &s.rva).chain(&hooked) {
            report(site, 0, 0);
        }
        tracing::info!(
            trapped,
            hooked = hooked.len(),
            loops_only = which != Some(Which::All),
            "the title's write-backs replaced by ud2 (VICTORY_CLWB_SITES) or hooked (VICTORY_CLWB_HOOK), and told"
        );
        Applied { trapped, hooked: hooked.len() }
    }

    /// Writes `ud2` at `at` in code, the page made writable for it and put back.
    ///
    /// # Safety
    /// `at` and the byte after it are mapped code that no thread runs.
    unsafe fn write_ud2(at: usize) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut old = 0;
        // SAFETY: by the caller; the protection is put back.
        unsafe {
            if VirtualProtect(at as *const _, 2, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return false;
            }
            let place = std::slice::from_raw_parts_mut(at as *mut u8, 2);
            let done = super::put_ud2(place, 0).is_some();
            VirtualProtect(at as *const _, 2, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, 2);
            done && std::slice::from_raw_parts(at as *const u8, 2) == UD2
        }
    }

    fn registers(c: &CONTEXT) -> [u64; 16] {
        [c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15]
    }

    /// An illegal instruction at `context.Rip`: if it is a replaced place, the range is reported
    /// and the place stepped over ([`step`]); whether it was one. Nothing is looked up while the
    /// switch is off.
    ///
    /// # Safety
    /// `context` is the faulting thread's, from the exception being dispatched.
    pub(crate) unsafe fn emulate(context: &mut CONTEXT) -> bool {
        let Some(table) = TABLE.get() else {
            return false;
        };
        let Some(site) = table.get(context.Rip as usize) else {
            return false;
        };
        let Some(done) = step(site, &registers(context)) else {
            return false;
        };
        if let Some(report) = REPORT.get() {
            report(site.rva, done.start as usize, done.len as usize);
        }
        if let Some((reg, value, flags)) = done.ends {
            *crate::crash::gpr(context, reg) = value;
            context.EFlags = context.EFlags & !crate::crash::CMP_FLAGS | flags;
        }
        context.Rip += done.skip as u64;
        true
    }

    /// Replaces the places of `which` in the `len` bytes of code at `base` (our own memory) as
    /// [`apply_asked`] does, for tests: the places.
    ///
    /// # Safety
    /// `len` bytes at `base` are mapped code that no thread runs.
    #[cfg(test)]
    pub(super) unsafe fn apply_to(base: *const u8, len: usize, which: Which) -> Vec<Site> {
        let mut sites = {
            // SAFETY: by the caller; read before anything is written.
            let code = unsafe { std::slice::from_raw_parts(base, len) };
            sites_of(code, base as usize, 0, &find(code, which))
        };
        // SAFETY: by the caller.
        sites.retain(|site| unsafe { write_ud2(site.at) });
        sites
    }
}

#[cfg(windows)]
pub(crate) use run::emulate;
#[cfg(windows)]
pub use run::{Report, apply_asked};

#[cfg(test)]
mod tests {
    use super::*;

    /// clwb [rax]; add rax, 0x40; cmp rax, rcx; jbe top (the title's, at 0x532f1b0).
    const CLWB_RAX: [u8; 13] = [0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3];
    /// clwb [r8]; add r8, 0x40; cmp r8, r9; jbe top (the title's, at 0x50f75f5).
    const CLWB_R8: [u8; 14] = [0x66, 0x41, 0x0f, 0xae, 0x30, 0x49, 0x83, 0xc0, 0x40, 0x4d, 0x39, 0xc8, 0x76, 0xf2];
    /// clflush [rdx]; add rdx, 0x40; cmp rdx, rsi; jbe top.
    const CLFLUSH_RDX: [u8; 12] = [0x0f, 0xae, 0x3a, 0x48, 0x83, 0xc2, 0x40, 0x48, 0x39, 0xf2, 0x76, 0xf4];
    /// clflush [r11]; add r11, 0x40; cmp r11, r10; jbe top.
    const CLFLUSH_R11: [u8; 13] = [0x41, 0x0f, 0xae, 0x3b, 0x49, 0x83, 0xc3, 0x40, 0x4d, 0x39, 0xd3, 0x76, 0xf3];
    /// clflushopt [rdi]; add rdi, 0x40; cmp rdi, rbx; jbe top.
    const CLFLUSHOPT_RDI: [u8; 13] = [0x66, 0x0f, 0xae, 0x3f, 0x48, 0x83, 0xc7, 0x40, 0x48, 0x39, 0xdf, 0x76, 0xf3];

    fn regs(set: &[(usize, u64)]) -> [u64; 16] {
        let mut r = [0u64; 16];
        for &(n, v) in set {
            r[n] = v;
        }
        r
    }

    fn site(bytes: &[u8], at: usize) -> Site {
        let mut kept = [0xcc; KEPT];
        kept[..bytes.len()].copy_from_slice(bytes);
        Site { at, rva: at, kind: flush_len(bytes).unwrap().0, bytes: kept }
    }

    #[test]
    fn write_back_loops_with_several_registers() {
        for (code, kind, base, limit, len) in [
            (&CLWB_RAX[..], Flush::Clwb, 0, 1, 13),
            (&CLWB_R8[..], Flush::Clwb, 8, 9, 14),
            (&CLFLUSH_RDX[..], Flush::Clflush, 2, 6, 12),
            (&CLFLUSH_R11[..], Flush::Clflush, 11, 10, 13),
            (&CLFLUSHOPT_RDI[..], Flush::Clflushopt, 7, 3, 13),
        ] {
            let pass = flush_loop(code).unwrap_or_else(|| panic!("{code:02x?}"));
            assert_eq!((pass.kind, pass.base, pass.limit, pass.len), (kind, base, limit, len), "{code:02x?}");
        }
        // A clflush loop whose jump does not come back to its first byte.
        let mut wrong = CLFLUSH_RDX;
        wrong[11] = 0xf3;
        assert!(flush_loop(&wrong).is_none());
        // xsaveopt (no 66, /6) is not one.
        assert!(flush_loop(&[0x0f, 0xae, 0x32, 0x48, 0x83, 0xc2, 0x40, 0x48, 0x39, 0xf2, 0x76, 0xf4]).is_none());
        // The lengths of single instructions.
        assert_eq!(flush_len(&[0x0f, 0xae, 0x38]), Some((Flush::Clflush, 3)));
        assert_eq!(flush_len(&[0x41, 0x0f, 0xae, 0x7c, 0x24, 0x08]), Some((Flush::Clflush, 6)));
        assert_eq!(flush_len(&[0x66, 0x0f, 0xae, 0x38]), Some((Flush::Clflushopt, 4)));
        assert_eq!(flush_len(&[0x0f, 0xae, 0xf8]), None, "sfence");
        assert_eq!(flush_len(&[0x0f, 0xae, 0x30]), None, "xsaveopt");
    }

    #[test]
    fn ranges_of_loops_and_single_instructions() {
        // A loop from an aligned base to a limit inside its last line: 3 lines.
        let s = site(&CLWB_RAX, 0x5000);
        let done = step(&s, &regs(&[(0, 0x10000), (1, 0x10080)])).unwrap();
        assert_eq!((done.start, done.len, done.skip), (0x10000, 0xc0, 13));
        assert_eq!(done.ends, Some((0, 0x100c0, cmp_flags(0x100c0, 0x10080))));
        // From inside a line: the lines that base, base + 64, ... are in.
        let s = site(&CLWB_R8, 0x5000);
        let done = step(&s, &regs(&[(8, 0x10010), (9, 0x10080)])).unwrap();
        assert_eq!((done.start, done.len, done.skip), (0x10000, 0x80, 14));
        assert_eq!(done.ends.map(|e| e.1), Some(0x10090));
        // A limit below the base: one pass, one line.
        let s = site(&CLFLUSH_R11, 0x5000);
        let done = step(&s, &regs(&[(11, 0x20040), (10, 0x20000)])).unwrap();
        assert_eq!((done.start, done.len, done.skip), (0x20040, 64, 13));
        // A loop that would run past the end of the address space: one instruction.
        let s = site(&CLFLUSH_RDX, 0x5000);
        let done = step(&s, &regs(&[(2, u64::MAX - 63), (6, u64::MAX)])).unwrap();
        assert_eq!((done.start, done.len, done.skip, done.ends), (u64::MAX - 63, 64, 3, None));
        // Single instructions: the line their operand is in.
        let r = regs(&[(0, 0x1234_5678), (4, 0x7000), (12, 0x100), (13, 0x2000)]);
        let one = |bytes: &[u8]| {
            let done = step(&site(bytes, 0x9000), &r).unwrap();
            (done.start, done.len, done.skip)
        };
        assert_eq!(one(&[0x66, 0x0f, 0xae, 0x70, 0x40]), (0x1234_5678 + 0x40 & !63, 64, 5)); // clwb [rax+0x40]
        assert_eq!(one(&[0x0f, 0xae, 0x7c, 0x24, 0xf8]), (0x7000 - 64, 64, 5)); // clflush [rsp-8]
        // clflush [r13+r12*4+0x100]
        assert_eq!(one(&[0x43, 0x0f, 0xae, 0xbc, 0xa5, 0x00, 0x01, 0, 0]), (0x2000 + 0x400 + 0x100, 64, 9));
        // clwb [rip+0x1000]: from the next instruction.
        assert_eq!(one(&[0x66, 0x0f, 0xae, 0x35, 0x00, 0x10, 0, 0]), (0x9008 + 0x1000 & !63, 64, 8));
        // clflush [0x4000] (SIB, no base, no index).
        assert_eq!(one(&[0x0f, 0xae, 0x3c, 0x25, 0x00, 0x40, 0, 0]), (0x4000, 64, 8));
    }

    /// A buffer of code with loops, single instructions, look-alikes and other `0f ae` forms.
    fn synthetic() -> (Vec<u8>, Vec<(usize, Flush, bool)>) {
        let mut code = vec![0x90; 4];
        let mut expect = Vec::new();
        let mut put = |code: &mut Vec<u8>, bytes: &[u8], found: Option<(Flush, bool)>| {
            if let Some((kind, looped)) = found {
                expect.push((code.len(), kind, looped));
            }
            code.extend_from_slice(bytes);
            code.push(0xc3);
        };
        put(&mut code, &CLWB_RAX, Some((Flush::Clwb, true)));
        put(&mut code, &CLWB_R8, Some((Flush::Clwb, true)));
        put(&mut code, &CLFLUSH_RDX, Some((Flush::Clflush, true)));
        put(&mut code, &CLFLUSHOPT_RDI, Some((Flush::Clflushopt, true)));
        put(&mut code, &[0x66, 0x0f, 0xae, 0x70, 0x40], Some((Flush::Clwb, false))); // clwb [rax+0x40]
        put(&mut code, &[0x41, 0x0f, 0xae, 0x39], Some((Flush::Clflush, false))); // clflush [r9]
        // call rel32 whose bytes read as clflush [rax] (the game has three of these).
        put(&mut code, &[0xe8, 0x0f, 0xae, 0x38, 0x04], None);
        put(&mut code, &[0x0f, 0xae, 0xf8], None); // sfence
        put(&mut code, &[0x0f, 0xae, 0x30], None); // xsaveopt [rax]
        put(&mut code, &[0x66, 0x0f, 0xae, 0xf0], None); // register form
        code.extend([0x0f, 0xae]); // cut short at the end
        (code, expect)
    }

    #[test]
    fn the_scanner_finds_write_backs_and_replaces_what_is_asked() {
        let (code, expect) = synthetic();
        let loops = find(&code, Which::Loops);
        // The call's bytes are found too, but never replaced.
        let call = code.windows(2).position(|w| w == [0xe8, 0x0f]).unwrap() + 1;
        let mut want: Vec<(usize, Flush, bool)> = expect.clone();
        want.push((call, Flush::Clflush, false));
        want.sort_unstable_by_key(|w| w.0);
        assert_eq!(loops.iter().map(|f| (f.offset, f.kind, f.looped)).collect::<Vec<_>>(), want);
        assert!(loops.iter().all(|f| f.patched == f.looped));
        let all = find(&code, Which::All);
        for f in &all {
            assert_eq!(f.patched, f.offset != call, "{f:?}");
        }
        assert_eq!(which_asked(Some("1")), Some(Which::Loops));
        assert_eq!(which_asked(Some("all")), Some(Which::All));
        assert_eq!(which_asked(Some("0")), None);
        assert_eq!(which_asked(None), None);
        assert!(hook_asked(Some("1")) && hook_asked(Some(" 1 ")));
        assert!(!hook_asked(Some("0")) && !hook_asked(Some("all")) && !hook_asked(None));
        // A mov of a 64-bit constant whose bytes read as one.
        assert!(inside_other(&[0x48, 0xb8, 1, 2, 3, 0x0f, 0xae, 0x38, 9, 9], 5));
        assert!(inside_other(&[0x0f, 0x84, 0x0f, 0xae, 0x38, 0], 2));
        assert!(!inside_other(&[0xc3, 0x90, 0x0f, 0xae, 0x38], 2));
    }

    #[test]
    fn the_site_table_and_replacing_bytes() {
        let (code, _) = synthetic();
        let found = find(&code, Which::Loops);
        let sites = sites_of(&code, 0x40_0000, 0x1000, &found);
        assert_eq!(sites.len(), 4);
        let table = Table::new(sites.iter().rev().copied().collect());
        for (f, s) in found.iter().filter(|f| f.patched).zip(&sites) {
            let got = table.get(0x40_0000 + f.offset).unwrap();
            assert_eq!(got, s);
            assert_eq!(got.rva, 0x1000 + f.offset);
            assert_eq!(&got.bytes[..f.len], &code[f.offset..f.offset + f.len]);
            assert_eq!(flush_loop(&got.bytes).map(|p| p.kind), Some(f.kind));
        }
        assert!(table.get(0x40_0001).is_none());
        // Replaced and put back.
        let mut patched = code.clone();
        let olds: Vec<[u8; 2]> = sites.iter().map(|s| put_ud2(&mut patched, s.at - 0x40_0000).unwrap()).collect();
        for s in &sites {
            assert_eq!(patched[s.at - 0x40_0000..][..2], UD2);
        }
        assert!(put_ud2(&mut patched, sites[0].at - 0x40_0000).is_none(), "twice");
        assert!(put_ud2(&mut patched, code.len() - 1).is_none(), "past the end");
        assert_ne!(patched, code);
        for (s, old) in sites.iter().zip(olds) {
            assert!(take_ud2(&mut patched, s.at - 0x40_0000, old));
        }
        assert_eq!(patched, code);
        assert!(!take_ud2(&mut patched, 0, [0, 0]), "no ud2 there");
    }

    /// The replacement in executable memory of our own: `ud2` where the loops begin, the page's
    /// protection as before, and stepping over a replaced loop as the handler does.
    #[cfg(windows)]
    #[test]
    fn replaced_in_code_and_stepped_over() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect, VirtualQuery,
        };
        let (code, _) = synthetic();
        // SAFETY: memory of our own, written and looked at inside it; never run.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old), 0);
            let sites = run::apply_to(page, code.len(), Which::Loops);
            assert_eq!(sites.len(), 4);
            for s in &sites {
                assert_eq!(std::slice::from_raw_parts(s.at as *const u8, 2), UD2);
            }
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(page.cast(), &mut m, size_of_val(&m));
            assert_eq!(m.Protect, PAGE_EXECUTE_READ);
            // The kept bytes still decode; the first loop done whole from rax to rcx.
            let done = step(&sites[0], &regs(&[(0, 0x8000), (1, 0x8fc0)])).unwrap();
            assert_eq!((done.start, done.len, done.skip), (0x8000, 0x1000, 13));
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }
}
