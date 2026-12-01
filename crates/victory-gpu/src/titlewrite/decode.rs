//! The stores of x86-64 code that [`super::store`] does in the title's place:
//! moves from a register or a constant, arithmetic of those with memory
//! (locked or not, `adc` and `sbb` too), `neg` and `not`, the setting,
//! clearing and flipping of a bit (`bts`, `btr`, `btc`), `setcc`, exchanges,
//! the string moves and fills (`movs`, `stos`, repeated or not), the 4, 8,
//! 16 and 32 byte stores of the vector registers, `pextrw` to memory, the
//! 16, 32 and 64 byte stores of a register in EVEX (AVX-512), whole or by a
//! mask register that merges, and `vpmaskmovd/q`. Everything else is `None`.

use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering::SeqCst};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Alu {
    Add,
    Or,
    /// Add and subtract with the carry flag.
    Adc,
    Sbb,
    And,
    Sub,
    Xor,
    /// Of the memory alone (`with` is not used).
    Neg,
    Not,
}

/// What `bts`, `btr` and `btc` do to their bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bit {
    Set,
    Clear,
    Flip,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Op {
    /// These bytes (the low `size` of them).
    Put([u8; 64]),
    /// With a value; `keeps` carry (`inc`, `dec`).
    Alu { alu: Alu, with: u64, keeps: bool },
    /// With a register, which gets what was there.
    Xchg(Register),
    Xadd(Register),
    Cmpxchg(Register),
    /// Bit `bit` of the value the store's address holds; the carry flag
    /// gets what it was.
    Bit { bit: u32, does: Bit },
    /// `movs` (bytes from the title's `from`) or `stos` (the low `element`
    /// bytes of rax, over and over): [`Store::size`] bytes of it, to the end
    /// of the block at the most. `repeat`: with `rep`, which counts rcx down.
    String { from: Option<usize>, element: usize, repeat: bool },
    /// The elements of `element` bytes of `bytes` whose bit in `mask` is
    /// set, each to its place in the operand; the store's address is that
    /// of the first of them, `skip` bytes into the operand.
    Masked { bytes: [u8; 64], element: usize, mask: u64, skip: usize },
}

/// A general register, or (`high`) the second byte of one of the first four.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Register {
    number: usize,
    high: bool,
}

pub(super) struct Store {
    /// Where it stores, and how many bytes.
    pub(super) at: usize,
    pub(super) size: usize,
    /// The instruction's length (a repeated string instruction that is not
    /// done when the block ends is not gone past: see [`Store::run`]).
    pub(super) len: usize,
    op: Op,
    locked: bool,
}

fn general(c: &CONTEXT, number: usize) -> u64 {
    match number {
        0 => c.Rax,
        1 => c.Rcx,
        2 => c.Rdx,
        3 => c.Rbx,
        4 => c.Rsp,
        5 => c.Rbp,
        6 => c.Rsi,
        7 => c.Rdi,
        8 => c.R8,
        9 => c.R9,
        10 => c.R10,
        11 => c.R11,
        12 => c.R12,
        13 => c.R13,
        14 => c.R14,
        _ => c.R15,
    }
}

fn general_mut(c: &mut CONTEXT, number: usize) -> &mut u64 {
    match number {
        0 => &mut c.Rax,
        1 => &mut c.Rcx,
        2 => &mut c.Rdx,
        3 => &mut c.Rbx,
        4 => &mut c.Rsp,
        5 => &mut c.Rbp,
        6 => &mut c.Rsi,
        7 => &mut c.Rdi,
        8 => &mut c.R8,
        9 => &mut c.R9,
        10 => &mut c.R10,
        11 => &mut c.R11,
        12 => &mut c.R12,
        13 => &mut c.R13,
        14 => &mut c.R14,
        _ => &mut c.R15,
    }
}

impl Register {
    /// Operand `number` of `size` bytes, with or without a REX prefix.
    fn of(number: usize, size: usize, rex: bool) -> Register {
        if size == 1 && !rex && (4..8).contains(&number) {
            Register { number: number - 4, high: true }
        } else {
            Register { number, high: false }
        }
    }

    fn get(self, c: &CONTEXT) -> u64 {
        general(c, self.number) >> if self.high { 8 } else { 0 }
    }

    /// As an instruction writes it: 32 bits clear the rest, fewer leave it.
    fn put(self, c: &mut CONTEXT, value: u64, size: usize) {
        let register = general_mut(c, self.number);
        let shift = if self.high { 8 } else { 0 };
        *register = match size {
            8 => value,
            4 => value & 0xffff_ffff,
            _ => *register & !(mask(size) << shift) | (value & mask(size)) << shift,
        };
    }
}

fn mask(size: usize) -> u64 {
    if size >= 8 { u64::MAX } else { (1 << (size * 8)) - 1 }
}

/// The upper half of vector register `reg`, where the context has it; nothing
/// in it if the thread used none.
fn upper(c: &CONTEXT, reg: usize) -> Option<[u8; 16]> {
    use windows_sys::Win32::System::Diagnostics::Debug::{GetXStateFeaturesMask, LocateXStateFeature};
    const AVX: u32 = 2;
    let mut mask = 0;
    // SAFETY: a context as the system passes it to a handler (the calls
    // change nothing of it).
    unsafe {
        if GetXStateFeaturesMask(c, &mut mask) == 0 {
            return None;
        }
        if mask >> AVX & 1 == 0 {
            return Some([0; 16]);
        }
        let mut len = 0;
        let at = LocateXStateFeature(c, AVX, &mut len) as *const [u8; 16];
        (!at.is_null() && len as usize >= 16 * 16).then(|| at.add(reg).read_unaligned())
    }
}

/// `out.len()` bytes from `at` in the context's room for extended-state
/// feature `feature`: zeros if the thread has the feature as it starts (its
/// bit not set in the context's mask). `None` if the context has no room for
/// it.
fn xstate(c: &CONTEXT, feature: u32, at: usize, out: &mut [u8]) -> Option<()> {
    use windows_sys::Win32::System::Diagnostics::Debug::{GetXStateFeaturesMask, LocateXStateFeature};
    let mut mask = 0;
    // SAFETY: a context as the system passes it to a handler (the calls
    // change nothing of it), and its room for the feature, `len` bytes.
    unsafe {
        if GetXStateFeaturesMask(c, &mut mask) == 0 {
            return None;
        }
        let mut len = 0;
        let there = LocateXStateFeature(c, feature, &mut len) as *const u8;
        if there.is_null() || (len as usize) < at + out.len() {
            return None;
        }
        if mask >> feature & 1 == 0 {
            out.fill(0);
        } else {
            std::ptr::copy_nonoverlapping(there.add(at), out.as_mut_ptr(), out.len());
        }
    }
    Some(())
}

/// The low `length` bytes (16, 32 or 64) of vector register `reg` (0 to 31),
/// where the context has them.
fn register(c: &CONTEXT, reg: usize, length: usize) -> Option<[u8; 64]> {
    // The upper 256 bits of zmm0 to zmm15, 32 bytes each; zmm16 to zmm31,
    // 64 bytes each.
    const ZMM_HIGH: u32 = 6;
    const ZMM_MORE: u32 = 7;
    let mut bytes = [0; 64];
    if reg >= 16 {
        xstate(c, ZMM_MORE, (reg - 16) * 64, &mut bytes[..length])?;
        return Some(bytes);
    }
    // SAFETY: the registers, whichever way they are named.
    let x = unsafe { &c.Anonymous.FltSave }.XmmRegisters[reg];
    bytes[..8].copy_from_slice(&x.Low.to_le_bytes());
    bytes[8..16].copy_from_slice(&x.High.to_le_bytes());
    if length > 16 {
        bytes[16..32].copy_from_slice(&upper(c, reg)?);
    }
    if length > 32 {
        xstate(c, ZMM_HIGH, reg * 32, &mut bytes[32..64])?;
    }
    Some(bytes)
}

/// The store at the start of `code`, which the registers are those of.
pub(super) fn store(code: &[u8], c: &CONTEXT) -> Option<Store> {
    // (In a cell: the string instructions want the length before the end.)
    let at = std::cell::Cell::new(0);
    let next = || {
        let byte = code.get(at.get()).copied();
        at.set(at.get() + 1);
        byte
    };
    let (mut locked, mut narrow, mut repeat, mut long) = (false, false, 0u8, false);
    let mut byte = next()?;
    loop {
        match byte {
            0xf0 => locked = true,
            0x66 => narrow = true,
            0xf2 | 0xf3 => repeat = byte,
            // (Of data and stack segments nothing is used; branch hints.)
            0x2e | 0x36 | 0x3e | 0x26 => {}
            _ => break,
        }
        byte = next()?;
    }
    let mut rex = 0u8;
    if byte & 0xf0 == 0x40 {
        rex = byte;
        byte = next()?;
    }
    // The string instructions, which have no ModRM byte.
    if matches!(byte, 0xa4 | 0xa5 | 0xaa | 0xab) {
        return string(byte, at.get(), c, locked, narrow, repeat, rex & 8 != 0);
    }
    // The opcode map: 1 for 0F, 2 for 0F 38, 3 for 0F 3A (0: one byte).
    let mut map = 0u8;
    // The vector prefixes, with their own forms of the others.
    let vector = match byte {
        0xc5 if rex == 0 => {
            let b = next()?;
            rex = if b & 0x80 == 0 { 0x44 } else { 0x40 };
            map = 1;
            Some(b)
        }
        0xc4 if rex == 0 => {
            let (b, d) = (next()?, next()?);
            map = b & 0x1f;
            if !(1..=3).contains(&map) {
                return None;
            }
            rex = 0x40 | (!b >> 5 & 7) | (d >> 4 & 8);
            Some(d)
        }
        _ => None,
    };
    // The third register (vvvv), where one is named.
    let mut third = 0;
    if let Some(b) = vector {
        if narrow || repeat != 0 || locked {
            return None;
        }
        long = b & 4 != 0;
        // (A store has no third register, but vpmaskmov's mask.)
        third = (!b >> 3 & 15) as usize;
        if third != 0 && map != 2 {
            return None;
        }
        (narrow, repeat) = match b & 3 {
            0 => (false, 0),
            1 => (true, 0),
            2 => (false, 0xf3),
            _ => (false, 0xf2),
        };
        byte = next()?;
    }
    // EVEX (AVX-512): of it only the stores of a vector register, whole or
    // by a mask that merges, of the 0F map. The vector's length in bytes,
    // whether the register is one of 16 to 31 (R'), and the mask register
    // (0: none).
    let mut evex: Option<(usize, bool, usize)> = None;
    if byte == 0x62 && rex == 0 && vector.is_none() {
        if narrow || repeat != 0 || locked {
            return None;
        }
        let (p0, p1, p2) = (next()?, next()?, next()?);
        // P0: R X B R' inverted, two bits that are 0, the map (0F). P1: W,
        // vvvv inverted (1111: no third register), a bit that is 1, the
        // implied prefix. P2: z (zeroing, 0: a store cannot zero), L'L, b
        // (broadcast, 0), V' inverted (1), aaa (the mask register, 0: none).
        if p0 & 0x0f != 1 || p1 & 0x7c != 0x7c || p2 & 0x98 != 0x08 {
            return None;
        }
        let length = match p2 >> 5 & 3 {
            0 => 16,
            1 => 32,
            2 => 64,
            _ => return None,
        };
        rex = 0x40 | (!p0 >> 5 & 7) | (p1 >> 4 & 8);
        (narrow, repeat) = match p1 & 3 {
            0 => (false, 0),
            1 => (true, 0),
            2 => (false, 0xf3),
            _ => (false, 0xf2),
        };
        evex = Some((length, p0 & 0x10 == 0, (p2 & 7) as usize));
        map = 1;
        byte = next()?;
    }
    if map == 0 && byte == 0x0f {
        byte = next()?;
        map = match byte {
            0x38 => 2,
            0x3a => 3,
            _ => 1,
        };
        if map != 1 {
            byte = next()?;
        }
    }
    let two = map != 0;
    let wide = rex & 8 != 0;
    let modrm = next()?;
    let (mode, reg, rm) = (modrm >> 6, (modrm >> 3 & 7) as usize | (rex as usize & 4) << 1, modrm & 7);
    if mode == 3 {
        return None;
    }
    // The address, all but what hangs on the instruction's length.
    let mut address = 0u64;
    let mut on_rip = false;
    let mut base = Some(rm as usize | (rex as usize & 1) << 3);
    if rm == 4 {
        let sib = next()?;
        let index = (sib >> 3 & 7) as usize | (rex as usize & 2) << 2;
        if index != 4 {
            address = general(c, index) << (sib >> 6);
        }
        base = Some((sib & 7) as usize | (rex as usize & 1) << 3);
        if sib & 7 == 5 && mode == 0 {
            base = None;
        }
    } else if rm == 5 && mode == 0 {
        base = None;
        on_rip = true;
    }
    if let Some(base) = base {
        address = address.wrapping_add(general(c, base));
    }
    let displacement = match mode {
        // (EVEX counts a byte's displacement in vectors: disp8*N, N the
        // whole vector for these stores.)
        1 => i64::from(next()? as i8) * evex.map_or(1, |(length, ..)| length as i64),
        2 => i64::from(i32::from_le_bytes([next()?, next()?, next()?, next()?])),
        _ if base.is_none() => i64::from(i32::from_le_bytes([next()?, next()?, next()?, next()?])),
        _ => 0,
    };
    address = address.wrapping_add(displacement as u64);

    let words = if wide {
        8
    } else if narrow {
        2
    } else {
        4
    };
    let put = |value: u64| {
        let mut bytes = [0; 64];
        bytes[..8].copy_from_slice(&value.to_le_bytes());
        Op::Put(bytes)
    };
    let of = |size: usize| Register::of(reg, size, rex != 0);
    let vector_bytes = || {
        // SAFETY: the registers, whichever way they are named.
        let x = unsafe { &c.Anonymous.FltSave }.XmmRegisters[reg];
        let mut bytes = [0; 64];
        bytes[..8].copy_from_slice(&x.Low.to_le_bytes());
        bytes[8..16].copy_from_slice(&x.High.to_le_bytes());
        bytes
    };
    let alu_of = |kind: u8| match kind {
        0 => Some(Alu::Add),
        1 => Some(Alu::Or),
        2 => Some(Alu::Adc),
        3 => Some(Alu::Sbb),
        4 => Some(Alu::And),
        5 => Some(Alu::Sub),
        6 => Some(Alu::Xor),
        _ => None,
    };
    let bits = |size: usize| size as u32 * 8;
    let (op, size) = if let Some((length, high, mask)) = evex {
        // The element a mask counts: vmovups, vmovaps (W0) dwords and their
        // pd forms (66, W1) qwords; vmovdqa32/64 (66) and vmovdqu32/64 (F3)
        // dwords or qwords, vmovdqu8/16 (F2) bytes or words. The
        // non-temporal vmovntps/pd (W0, 66 W1) and vmovntdq (66, W0) take no
        // mask. Unmasked, all store the whole register.
        let element = match (byte, narrow, repeat) {
            (0x11 | 0x29, _, 0) if wide == narrow => if wide { 8 } else { 4 },
            (0x2b, _, 0) if wide == narrow && mask == 0 => 4,
            (0xe7, true, 0) if !wide && mask == 0 => 4,
            (0x7f, true, 0) | (0x7f, false, 0xf3) => if wide { 8 } else { 4 },
            (0x7f, false, 0xf2) => if wide { 2 } else { 1 },
            _ => return None,
        };
        let bytes = register(c, reg + if high { 16 } else { 0 }, length)?;
        if mask == 0 {
            (Op::Put(bytes), length)
        } else {
            let count = length / element;
            let mask = opmask(c, mask)? & if count == 64 { u64::MAX } else { (1 << count) - 1 };
            (Op::Masked { bytes, element, mask, skip: 0 }, length)
        }
    } else if map == 2 {
        // vpmaskmovd/q (VEX 66 0F38 8E, W0 dwords, W1 qwords): the elements
        // whose top bit is set in the same element of the third register.
        if vector.is_none() || byte != 0x8e || !narrow || repeat != 0 {
            return None;
        }
        let (length, element) = (if long { 32 } else { 16 }, if wide { 8 } else { 4 });
        let selector = register(c, third, length)?;
        let mask = (0..length / element).filter(|i| selector[(i + 1) * element - 1] & 0x80 != 0).fold(0u64, |m, i| m | 1 << i);
        (Op::Masked { bytes: register(c, reg, length)?, element, mask, skip: 0 }, length)
    } else if map == 3 {
        // pextrw to memory (66 0F3A 15, VEX W0): the word the constant picks.
        if byte != 0x15 || !narrow || repeat != 0 || long || vector.is_some() && wide {
            return None;
        }
        let from = usize::from(next()? & 7) * 2;
        let mut bytes = [0; 64];
        bytes[..2].copy_from_slice(&vector_bytes()[from..from + 2]);
        (Op::Put(bytes), 2)
    } else if long {
        if !matches!(
            (byte, narrow, repeat),
            (0x11 | 0x29 | 0x2b, _, 0) | (0x7f, true, 0) | (0x7f, false, 0xf3) | (0xe7, true, 0)
        ) {
            return None;
        }
        let mut bytes = vector_bytes();
        bytes[16..32].copy_from_slice(&upper(c, reg)?);
        (Op::Put(bytes), 32)
    } else if two {
        match (byte, narrow, repeat) {
            (0x11 | 0x29 | 0x2b, _, 0) | (0x7f, true, 0) | (0x7f, false, 0xf3) | (0xe7, true, 0) => (Op::Put(vector_bytes()), 16),
            (0x11, false, 0xf3) => (Op::Put(vector_bytes()), 4),
            (0x11, false, 0xf2) | (0x13, _, 0) | (0xd6, true, 0) => (Op::Put(vector_bytes()), 8),
            (0x17, _, 0) => {
                let mut bytes = vector_bytes();
                bytes.copy_within(8..16, 0);
                (Op::Put(bytes), 8)
            }
            (0x7e, true, 0) => (Op::Put(vector_bytes()), if wide { 8 } else { 4 }),
            _ if vector.is_some() || repeat != 0 => return None,
            (0xc3, false, _) => (put(of(words).get(c)), words),
            (0xb0 | 0xb1, _, _) => {
                let size = if byte & 1 == 0 { 1 } else { words };
                (Op::Cmpxchg(of(size)), size)
            }
            (0xc0 | 0xc1, _, _) => {
                let size = if byte & 1 == 0 { 1 } else { words };
                (Op::Xadd(of(size)), size)
            }
            // setcc: a byte, 1 or 0.
            (0x90..=0x9f, false, _) => (put(u64::from(condition(byte & 15, c.EFlags))), 1),
            // bts, btr, btc by a register: its value, signed, counts bits
            // from the address, and the word that holds that bit is the one
            // written.
            (0xab | 0xb3 | 0xbb, _, _) => {
                let offset = signed(of(words).get(c), words);
                address = address.wrapping_add(((offset >> bits(words).trailing_zeros()) * words as i64) as u64);
                let does = match byte {
                    0xab => Bit::Set,
                    0xb3 => Bit::Clear,
                    _ => Bit::Flip,
                };
                (Op::Bit { bit: (offset as u32) & (bits(words) - 1), does }, words)
            }
            // By a constant, which counts within the word alone.
            (0xba, _, _) if reg & 7 >= 5 => {
                let does = match reg & 7 {
                    5 => Bit::Set,
                    6 => Bit::Clear,
                    _ => Bit::Flip,
                };
                (Op::Bit { bit: u32::from(next()?) & (bits(words) - 1), does }, words)
            }
            _ => return None,
        }
    } else {
        if repeat != 0 {
            return None;
        }
        let size = if byte & 1 == 0 { 1 } else { words };
        let constant = |bytes: usize| -> Option<u64> {
            Some(match bytes {
                1 => next()? as i8 as i64 as u64,
                2 => i64::from(i16::from_le_bytes([next()?, next()?])) as u64,
                _ => i64::from(i32::from_le_bytes([next()?, next()?, next()?, next()?])) as u64,
            })
        };
        match byte {
            0x88 | 0x89 => (put(of(size).get(c)), size),
            0xc6 | 0xc7 if reg & 7 == 0 => (put(constant(size)?), size),
            0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29 | 0x30 | 0x31 => {
                (Op::Alu { alu: alu_of(byte >> 3)?, with: of(size).get(c), keeps: false }, size)
            }
            0xf6 | 0xf7 if matches!(reg & 7, 2 | 3) => {
                (Op::Alu { alu: if reg & 7 == 2 { Alu::Not } else { Alu::Neg }, with: 0, keeps: false }, size)
            }
            0x80 | 0x81 | 0x83 => {
                let alu = alu_of(reg as u8 & 7)?;
                (Op::Alu { alu, with: constant(if byte == 0x81 { size } else { 1 })?, keeps: false }, size)
            }
            0x86 | 0x87 => {
                locked = true;
                (Op::Xchg(of(size)), size)
            }
            0xfe | 0xff if reg & 7 < 2 => {
                (Op::Alu { alu: if reg & 7 == 0 { Alu::Add } else { Alu::Sub }, with: 1, keeps: true }, size)
            }
            _ => return None,
        }
    };
    if locked && matches!(op, Op::Put(_)) {
        return None;
    }
    // What is read of memory decides nothing but what is stored: no
    // register but the operand is written.
    let len = at.get();
    if on_rip {
        address = address.wrapping_add(c.Rip).wrapping_add(len as u64);
    }
    // A masked store writes, and faults at, its set elements alone: the
    // store is told from the first of them to the end of the last. With
    // none set it writes nothing, and cannot have faulted.
    if let Op::Masked { bytes, element, mask, .. } = op {
        if mask == 0 {
            return None;
        }
        let (first, end) = (mask.trailing_zeros() as usize * element, (64 - mask.leading_zeros() as usize) * element);
        let op = Op::Masked { bytes, element, mask, skip: first };
        return Some(Store { at: (address as usize).wrapping_add(first), size: end - first, len, op, locked });
    }
    Some(Store { at: address as usize, size, len, op, locked })
}

/// Opmask register `k` (1 to 7), where the context has it.
fn opmask(c: &CONTEXT, k: usize) -> Option<u64> {
    const KMASK: u32 = 5;
    let mut bytes = [0; 8];
    xstate(c, KMASK, k * 8, &mut bytes)?;
    Some(u64::from_le_bytes(bytes))
}

/// `movs` or `stos` (`byte`, the instruction `len` bytes long): from rdi to
/// the end of its block at the most, or `None`. The processor stops a
/// repeated one where it faults with rcx, rsi and rdi as far as it got, and
/// starts it again there, so the rest after the block is the processor's.
fn string(byte: u8, len: usize, c: &CONTEXT, locked: bool, narrow: bool, repeat: u8, wide: bool) -> Option<Store> {
    const DF: u32 = 0x400;
    const BLOCK: usize = crate::watch::PAGE;
    // (Backwards ones are left, and so is `repne`, which the manuals do not
    // give these.)
    if locked || repeat == 0xf2 || c.EFlags & DF != 0 {
        return None;
    }
    let element = if byte & 1 == 0 {
        1
    } else if wide {
        8
    } else if narrow {
        2
    } else {
        4
    };
    let count = if repeat == 0xf3 { c.Rcx } else { 1 };
    let to = c.Rdi as usize;
    // (An element across the block's end, too, is left.)
    let n = count.min(((BLOCK - to % BLOCK) / element) as u64) as usize;
    if n == 0 {
        return None;
    }
    let size = n * element;
    let from = (byte < 0xaa).then_some(c.Rsi as usize);
    // A copy onto itself, which the processor makes element by element, is
    // left.
    if from.is_some_and(|from| from < to.wrapping_add(size) && to < from.wrapping_add(size)) {
        return None;
    }
    Some(Store { at: to, size, len, op: Op::String { from, element, repeat: repeat == 0xf3 }, locked: false })
}

/// `v`, the low `size` bytes of it, as a signed number.
fn signed(v: u64, size: usize) -> i64 {
    let shift = 64 - size as u32 * 8;
    ((v << shift) as i64) >> shift
}

/// Whether condition `cc` (the low four bits of `setcc`, `jcc`) holds.
fn condition(cc: u8, flags: u32) -> bool {
    let on = |flag: u32| flags & flag != 0;
    let holds = match cc >> 1 {
        0 => on(OF),
        1 => on(CF),
        2 => on(ZF),
        3 => on(CF) || on(ZF),
        4 => on(SF),
        5 => on(PF),
        6 => on(SF) != on(OF),
        _ => on(ZF) || on(SF) != on(OF),
    };
    holds != (cc & 1 != 0)
}

const CF: u32 = 1;
const PF: u32 = 4;
const AF: u32 = 0x10;
const ZF: u32 = 0x40;
const SF: u32 = 0x80;
const OF: u32 = 0x800;

/// The result of an operation on `size` bytes and the flags it leaves.
fn arithmetic(alu: Alu, a: u64, b: u64, size: usize, keeps: bool, flags: u32) -> (u64, u32) {
    let m = mask(size);
    let (a, b) = (a & m, b & m);
    match alu {
        // `not` leaves every flag; `neg` sets them as 0 minus the value.
        Alu::Not => return (!a & m, flags),
        Alu::Neg => return arithmetic(Alu::Sub, 0, a, size, false, flags),
        _ => {}
    }
    let top = |v: u64| v >> (size * 8 - 1) & 1 != 0;
    let carry = u64::from(matches!(alu, Alu::Adc | Alu::Sbb) && flags & CF != 0);
    let r = match alu {
        Alu::Add | Alu::Adc => a.wrapping_add(b).wrapping_add(carry),
        Alu::Or => a | b,
        Alu::And => a & b,
        Alu::Sub | Alu::Sbb => a.wrapping_sub(b).wrapping_sub(carry),
        _ => a ^ b,
    } & m;
    let mut out = flags & !(CF | PF | AF | ZF | SF | OF);
    let mut flag = |set: bool, flag: u32| out |= if set { flag } else { 0 };
    flag(r == 0, ZF);
    flag(top(r), SF);
    flag((r as u8).count_ones().is_multiple_of(2), PF);
    match alu {
        Alu::Add | Alu::Adc => {
            flag(u128::from(a) + u128::from(b) + u128::from(carry) > u128::from(m), CF);
            flag(top((a ^ r) & (b ^ r)), OF);
            flag((a ^ b ^ r) & 16 != 0, AF);
        }
        Alu::Sub | Alu::Sbb => {
            flag(u128::from(a) < u128::from(b) + u128::from(carry), CF);
            flag(top((a ^ b) & (a ^ r)), OF);
            flag((a ^ b ^ r) & 16 != 0, AF);
        }
        _ => {}
    }
    if keeps {
        out = out & !CF | flags & CF;
    }
    (r, out)
}

/// A value of `size` bytes in memory, changed by `f` as one if `locked`: what
/// was there (`None`: not aligned).
///
/// # Safety
/// `size` bytes can be read and written at `at`.
unsafe fn change(at: usize, size: usize, locked: bool, f: impl Fn(u64) -> u64) -> Option<u64> {
    if !locked {
        let mut bytes = [0u8; 8];
        // SAFETY (both): by the caller.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), size) };
        let was = u64::from_le_bytes(bytes);
        unsafe { std::ptr::copy_nonoverlapping(f(was).to_le_bytes().as_ptr(), at as *mut u8, size) };
        return Some(was);
    }
    if !at.is_multiple_of(size) {
        return None;
    }
    // SAFETY (all): by the caller, and aligned.
    Some(unsafe {
        match size {
            1 => u64::from(AtomicU8::from_ptr(at as *mut _).fetch_update(SeqCst, SeqCst, |v| Some(f(v.into()) as u8)).ok()?),
            2 => u64::from(AtomicU16::from_ptr(at as *mut _).fetch_update(SeqCst, SeqCst, |v| Some(f(v.into()) as u16)).ok()?),
            4 => u64::from(AtomicU32::from_ptr(at as *mut _).fetch_update(SeqCst, SeqCst, |v| Some(f(v.into()) as u32)).ok()?),
            _ => AtomicU64::from_ptr(at as *mut _).fetch_update(SeqCst, SeqCst, |v| Some(f(v))).ok()?,
        }
    })
}

impl Store {
    /// Whether it leaves the memory as it is, and what it leaves in the flags
    /// then; `None` for those of which that is not asked (locked ones,
    /// exchanges, bits, strings).
    ///
    /// # Safety
    /// [`Store::size`] bytes can be read at `at`.
    pub(super) unsafe fn same(&self, c: &CONTEXT) -> Option<(bool, u32)> {
        if self.locked || !matches!(self.op, Op::Put(_) | Op::Alu { .. }) {
            return None;
        }
        let mut there = [0u8; 64];
        // SAFETY: by the caller (64 bytes at the most).
        unsafe { std::ptr::copy_nonoverlapping(self.at as *const u8, there.as_mut_ptr(), self.size) };
        match self.op {
            Op::Put(bytes) => Some((there[..self.size] == bytes[..self.size], c.EFlags)),
            Op::Alu { alu, with, keeps } => {
                let was = u64::from_le_bytes(there[..8].try_into().expect("eight bytes")) & mask(self.size);
                let (value, flags) = arithmetic(alu, was, with, self.size, keeps, c.EFlags);
                Some((value == was, flags))
            }
            _ => None,
        }
    }

    /// Whether the loader may make it look before it writes
    /// (`victory_loader::write_sites`, which looks itself): an `or` of a byte
    /// with a constant, a move of 4 bytes or more; of the five bytes a jump
    /// needs.
    pub(super) fn can_look(&self, code: &[u8]) -> bool {
        let at = usize::from(code[0] & 0xf0 == 0x40);
        self.len >= 5
            && match self.op {
                Op::Alu { alu: Alu::Or, .. } => code[at] == 0x80,
                Op::Put(_) => matches!(code[0], 0xc4 | 0xc5) && self.size >= 16 || matches!(code[at], 0x89 | 0xc7),
                _ => false,
            }
    }

    /// Does it, with `to` for the address, and gives the registers what the
    /// instruction leaves in them (but the instruction pointer): how far
    /// that is to go on, the instruction's length or (a repeated string
    /// instruction with more to do) 0. `None`: nothing was done.
    ///
    /// # Safety
    /// [`Store::size`] bytes can be read and written at `to`.
    pub(super) unsafe fn run(&self, c: &mut CONTEXT, to: usize) -> Option<usize> {
        let (size, locked, m) = (self.size, self.locked, mask(self.size));
        // SAFETY (all `change`s): by the caller.
        match self.op {
            Op::Put(bytes) => {
                // As one, for those the processor stores as one.
                // SAFETY (all): by the caller, aligned where it must be.
                unsafe {
                    let low = u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]]);
                    match size {
                        1 => (to as *mut u8).write_volatile(bytes[0]),
                        2 if to.is_multiple_of(2) => (to as *mut u16).write_volatile(low as u16),
                        4 if to.is_multiple_of(4) => (to as *mut u32).write_volatile(low as u32),
                        8 if to.is_multiple_of(8) => (to as *mut u64).write_volatile(low),
                        _ => std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, size),
                    }
                }
            }
            Op::Alu { alu, with, keeps } => {
                let flags = c.EFlags;
                let was = unsafe { change(to, size, locked, |v| arithmetic(alu, v, with, size, keeps, flags).0) }?;
                c.EFlags = arithmetic(alu, was, with, size, keeps, flags).1;
            }
            Op::Xchg(register) => {
                let value = register.get(c) & m;
                let was = unsafe { change(to, size, true, |_| value) }?;
                register.put(c, was & m, size);
            }
            Op::Xadd(register) => {
                let value = register.get(c);
                let was = unsafe { change(to, size, locked, |v| v.wrapping_add(value) & m) }?;
                c.EFlags = arithmetic(Alu::Add, was, value, size, false, c.EFlags).1;
                register.put(c, was & m, size);
            }
            Op::Cmpxchg(register) => {
                let (value, expected) = (register.get(c) & m, c.Rax & m);
                let was = unsafe { change(to, size, locked, |v| if v & m == expected { value } else { v }) }?;
                let was = was & m;
                c.EFlags = arithmetic(Alu::Sub, expected, was, size, false, c.EFlags).1;
                if was != expected {
                    Register { number: 0, high: false }.put(c, was, size);
                }
            }
            Op::Bit { bit, does } => {
                let one = 1u64 << bit;
                let was = unsafe {
                    change(to, size, locked, |v| match does {
                        Bit::Set => v | one,
                        Bit::Clear => v & !one,
                        Bit::Flip => v ^ one,
                    })
                }?;
                // The carry flag is the bit. The manuals leave OF, SF, AF and
                // PF undefined and ZF as it was: all are left as they were.
                c.EFlags = c.EFlags & !CF | if was & one != 0 { CF } else { 0 };
            }
            Op::Masked { bytes, element, mask, skip } => {
                for n in (0..64 / element).filter(|n| mask >> n & 1 != 0) {
                    // SAFETY: by the caller: the element lies in the store's
                    // bytes, from its first set one to the end of its last.
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes[n * element..].as_ptr(), (to + n * element - skip) as *mut u8, element)
                    };
                }
            }
            Op::String { from, element, repeat } => {
                // SAFETY: by the caller; `from` is the title's, read where it can be.
                let done = unsafe { strings(to, size, from, c.Rax, element) };
                if done == 0 {
                    return None;
                }
                c.Rdi = c.Rdi.wrapping_add(done as u64);
                if from.is_some() {
                    c.Rsi = c.Rsi.wrapping_add(done as u64);
                }
                if repeat {
                    c.Rcx -= (done / element) as u64;
                    if c.Rcx != 0 {
                        return Some(0);
                    }
                }
            }
        }
        Some(self.len)
    }
}

/// `size` bytes at `to`: the title's from `from`, or the low `element` bytes
/// of `value` over and over. How many were put in: all of them, or as many
/// pieces of a source that could be read.
///
/// # Safety
/// `size` bytes can be written at `to`, a multiple of `element`.
unsafe fn strings(to: usize, size: usize, from: Option<usize>, value: u64, element: usize) -> usize {
    const PIECE: usize = 4096;
    let Some(from) = from else {
        let bytes = value.to_le_bytes();
        // SAFETY (all): by the caller.
        unsafe {
            if element == 1 {
                std::ptr::write_bytes(to as *mut u8, bytes[0], size);
            } else {
                for at in (to..to + size).step_by(element) {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, element);
                }
            }
        }
        return size;
    };
    // (Read safely: the source of the rest of the block is not known to be
    // there. A piece is a whole number of elements.)
    let mut piece = [0u8; PIECE];
    let mut done = 0;
    while done < size {
        let n = (size - done).min(PIECE);
        if !crate::host::read_into((from + done) as *const u8, &mut piece[..n]) {
            break;
        }
        // SAFETY: by the caller.
        unsafe { std::ptr::copy_nonoverlapping(piece.as_ptr(), (to + done) as *mut u8, n) };
        done += n;
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> CONTEXT {
        // SAFETY: plain data.
        unsafe { std::mem::zeroed() }
    }

    /// The instruction's address, size and length, with every register its
    /// number times 0x10000.
    fn decoded(code: &[u8]) -> Option<(usize, usize, usize)> {
        let mut c = context();
        for n in 0..16 {
            *general_mut(&mut c, n) = n as u64 * 0x10000;
        }
        c.Rip = 0x7000_0000;
        let mut padded = code.to_vec();
        padded.resize(15, 0xcc);
        store(&padded, &c).map(|s| (s.at, s.size, s.len))
    }

    #[test]
    fn stores_are_told_by_their_bytes() {
        // mov [rcx+rax+48h], rbx
        assert_eq!(decoded(&[0x48, 0x89, 0x5c, 0x01, 0x48]), Some((0x10048, 8, 5)));
        // mov [rbx], rdx
        assert_eq!(decoded(&[0x48, 0x89, 0x13]), Some((0x30000, 8, 3)));
        // or byte [r9+9eh], 1
        assert_eq!(decoded(&[0x41, 0x80, 0x89, 0x9e, 0, 0, 0, 1]), Some((0x9009e, 1, 8)));
        // lock dec dword [rcx+10h]
        assert_eq!(decoded(&[0xf0, 0xff, 0x49, 0x10]), Some((0x10010, 4, 4)));
        // lock xadd [r10+r12*8-1], eax
        assert_eq!(decoded(&[0xf0, 0x43, 0x0f, 0xc1, 0x44, 0xe2, 0xff]), Some((0xa0000 + 0xc0000 * 8 - 1, 4, 7)));
        // mov word [rsp], 1234h
        assert_eq!(decoded(&[0x66, 0xc7, 0x04, 0x24, 0x34, 0x12]), Some((0x40000, 2, 6)));
        // mov [rip+10h], al; mov byte [rip+10h], 5 (counted from its end)
        assert_eq!(decoded(&[0x88, 0x05, 0x10, 0, 0, 0]), Some((0x7000_0016, 1, 6)));
        assert_eq!(decoded(&[0xc6, 0x05, 0x10, 0, 0, 0, 5]), Some((0x7000_0017, 1, 7)));
        // mov [12345678h], eax (no base)
        assert_eq!(decoded(&[0x89, 0x04, 0x25, 0x78, 0x56, 0x34, 0x12]), Some((0x1234_5678, 4, 7)));
        // vmovaps [rsi+10h], xmm4; vmovaps [r12], xmm3; movups [rax], xmm9
        assert_eq!(decoded(&[0xc5, 0xf8, 0x29, 0x66, 0x10]), Some((0x60010, 16, 5)));
        assert_eq!(decoded(&[0xc4, 0xc1, 0x78, 0x29, 0x1c, 0x24]), Some((0xc0000, 16, 6)));
        assert_eq!(decoded(&[0x44, 0x0f, 0x11, 0x08]), Some((0, 16, 4)));
        // vmovss [rax], xmm0; movlps, movhps, vmovq, movd
        assert_eq!(decoded(&[0xc5, 0xfa, 0x11, 0x00]), Some((0, 4, 4)));
        assert_eq!(decoded(&[0x0f, 0x13, 0x00]), Some((0, 8, 3)));
        assert_eq!(decoded(&[0xc5, 0xf9, 0xd6, 0x00]), Some((0, 8, 4)));
        assert_eq!(decoded(&[0x66, 0x0f, 0x7e, 0x00]), Some((0, 4, 4)));
        // Not stores of these: a load, a register's, a string compare, a
        // thread's own memory, a compare, a test, a bit test alone, a shift.
        assert_eq!(decoded(&[0x48, 0x8b, 0x13]), None);
        assert_eq!(decoded(&[0x48, 0x89, 0xd3]), None);
        assert_eq!(decoded(&[0xf3, 0xa6]), None);
        assert_eq!(decoded(&[0x65, 0x48, 0x89, 0x13]), None);
        assert_eq!(decoded(&[0x83, 0x38, 1]), None);
        assert_eq!(decoded(&[0xf6, 0x00, 1]), None);
        assert_eq!(decoded(&[0x0f, 0xba, 0x20, 3]), None);
        assert_eq!(decoded(&[0xd1, 0x20]), None);
        // blend by a mask (vmaskmov is of another map), vmovss with a third
        // register.
        assert_eq!(decoded(&[0xc4, 0xe2, 0x79, 0x2e, 0x00]), None);
    }

    /// What the processor makes of `code` with rax as the address, rcx and
    /// rdx as operands; against [`Store::run`].
    fn against_the_processor(code: &[u8], seed: u64) {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        static PLACE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: fresh memory for code.
        let place = *PLACE.get_or_init(|| unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize
        });
        let spread = |n: u64| {
            let v = (seed + n).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ seed << 7;
            // Small, edge and large ones.
            match v >> 61 {
                0 => 0,
                1 => v & 1,
                2 => u64::MAX,
                3 => 0x8000_0000_0000_0000u64 | 0x8000 | 0x80 | 0x8000_0000,
                _ => v,
            }
        };
        // f(address, operand, compared, flags, out):
        // mov r11, rcx ; the address (its instruction takes [r11])
        // mov rax, r8 ; mov r10, r9 ; push r10 ; popfq ; <code> ; pushfq ; pop r10
        // mov rcx, [rsp+28h] ; mov [rcx], r10 ; mov [rcx+8], rdx ; mov [rcx+16], rax ; ret
        let mut f = vec![0x49, 0x89, 0xcb, 0x4c, 0x89, 0xc0, 0x41, 0x51, 0x9d];
        f.extend(code);
        f.extend([0x9c, 0x41, 0x5a, 0x48, 0x8b, 0x4c, 0x24, 0x28]);
        f.extend([0x4c, 0x89, 0x11, 0x48, 0x89, 0x51, 0x08, 0x48, 0x89, 0x41, 0x10, 0xc3]);
        type F = unsafe extern "system" fn(*mut u64, u64, u64, u64, *mut [u64; 3]);
        let (there, operand, compared) = (spread(1), spread(2), if seed.is_multiple_of(3) { spread(1) } else { spread(3) });
        let flags = 0x202 | (spread(4) & 0x8d5) as u32;
        let (mut memory, mut out) = (there, [0; 3]);
        // SAFETY: the code above, which keeps to the calling convention.
        unsafe {
            std::ptr::copy_nonoverlapping(f.as_ptr(), place as *mut u8, f.len());
            let f: F = std::mem::transmute(place);
            f(&mut memory, operand, compared, u64::from(flags), &mut out);
        }
        let mut c = context();
        let mut ours = there;
        (c.R11, c.Rdx, c.Rax, c.EFlags) = (&raw mut ours as u64, operand, compared, flags);
        let mut padded = code.to_vec();
        padded.resize(15, 0xcc);
        let store = store(&padded, &c).unwrap_or_else(|| panic!("{code:x?}"));
        assert_eq!((store.at, store.len), (&raw mut ours as usize, code.len()), "{code:x?}");
        // SAFETY: our word.
        assert_eq!(unsafe { store.run(&mut c, &raw mut ours as usize) }, Some(code.len()));
        assert_eq!(ours, memory, "{code:x?} of {there:x} with {operand:x}");
        assert_eq!((c.Rdx, c.Rax), (out[1], out[2]), "{code:x?} of {there:x} with {operand:x}, {compared:x}");
        // (`and`, `or` and `xor` leave AF as they like.)
        const SEEN: u32 = CF | PF | ZF | SF | OF;
        assert_eq!(c.EFlags & SEEN, out[0] as u32 & SEEN, "{code:x?} of {there:x} with {operand:x}");
    }

    #[test]
    fn stores_do_what_the_processor_does() {
        let mut codes: Vec<Vec<u8>> = Vec::new();
        // op [r11], rdx in all sizes; op [r11], constant; inc, dec; xchg, xadd, cmpxchg.
        for op in [0x00, 0x08, 0x20, 0x28, 0x30, 0x88, 0x86] {
            codes.push(vec![0x41, op, 0x13]);
            codes.push(vec![0x66, 0x41, op | 1, 0x13]);
            codes.push(vec![0x41, op | 1, 0x13]);
            codes.push(vec![0x49, op | 1, 0x13]);
            if op < 0x80 {
                codes.push(vec![0xf0, 0x41, op | 1, 0x13]);
                codes.push(vec![0xf0, 0x49, op | 1, 0x13]);
            }
        }
        for kind in [0u8, 1, 4, 5, 6] {
            let modrm = 0x03 | kind << 3;
            for constant in [1, 0x7f, 0x80, 0xff] {
                codes.push(vec![0x41, 0x80, modrm, constant]);
                codes.push(vec![0x41, 0x83, modrm, constant]);
                codes.push(vec![0x49, 0x83, modrm, constant]);
                codes.push(vec![0x66, 0x41, 0x83, modrm, constant]);
                codes.push(vec![0xf0, 0x41, 0x83, modrm, constant]);
                codes.push(vec![0x49, 0x81, modrm, 3, 0, 0, constant]);
                codes.push(vec![0x66, 0x41, 0x81, modrm, 3, constant]);
            }
        }
        for modrm in [0x03, 0x0b] {
            codes.push(vec![0x41, 0xfe, modrm]);
            codes.push(vec![0x41, 0xff, modrm]);
            codes.push(vec![0x49, 0xff, modrm]);
            codes.push(vec![0xf0, 0x41, 0xff, modrm]);
            codes.push(vec![0x66, 0x41, 0xff, modrm]);
        }
        for op in [0xb0, 0xc0] {
            codes.push(vec![0x41, 0x0f, op, 0x13]);
            codes.push(vec![0xf0, 0x41, 0x0f, op, 0x13]);
            codes.push(vec![0xf0, 0x66, 0x41, 0x0f, op | 1, 0x13]);
            codes.push(vec![0xf0, 0x41, 0x0f, op | 1, 0x13]);
            codes.push(vec![0xf0, 0x49, 0x0f, op | 1, 0x13]);
        }
        codes.push(vec![0x41, 0xc6, 0x03, 0x99]);
        codes.push(vec![0x66, 0x41, 0xc7, 0x03, 0x99, 0x88]);
        codes.push(vec![0x41, 0xc7, 0x03, 1, 2, 3, 0x84]);
        codes.push(vec![0x49, 0xc7, 0x03, 1, 2, 3, 0x84]);
        for code in &codes {
            for seed in 0..200 {
                against_the_processor(code, seed);
            }
        }
    }

    /// The second byte of a register, and 32 bits that clear the rest.
    #[test]
    fn registers_are_read_and_written_as_by_the_processor() {
        let mut c = context();
        c.Rax = 0x1122_3344_5566_7788;
        assert_eq!(Register::of(4, 1, false).get(&c) & 0xff, 0x77, "ah");
        assert_eq!(Register::of(4, 1, true), Register { number: 4, high: false }, "spl");
        Register { number: 0, high: true }.put(&mut c, 0xff, 1);
        assert_eq!(c.Rax, 0x1122_3344_5566_ff88);
        Register { number: 0, high: false }.put(&mut c, 0xabcd, 2);
        assert_eq!(c.Rax, 0x1122_3344_5566_abcd);
        Register { number: 0, high: false }.put(&mut c, u64::MAX, 4);
        assert_eq!(c.Rax, 0xffff_ffff);
    }

    #[test]
    fn more_stores_are_told_by_their_bytes() {
        // adc [rax], eax; sbb qword [rbx+rcx*4+10h], 7
        assert_eq!(decoded(&[0x11, 0x00]), Some((0, 4, 2)));
        assert_eq!(decoded(&[0x48, 0x83, 0x5c, 0x8b, 0x10, 7]), Some((0x70010, 8, 6)));
        // lock neg dword [rip+20h]; not byte [r8+r9*2-1]
        assert_eq!(decoded(&[0xf0, 0xf7, 0x1d, 0x20, 0, 0, 0]), Some((0x7000_0027, 4, 7)));
        assert_eq!(decoded(&[0x43, 0xf6, 0x54, 0x48, 0xff]), Some((0x80000 + 0x90000 * 2 - 1, 1, 5)));
        // bts [rdx], ecx: bit 10000h counts 2000h bytes on.
        assert_eq!(decoded(&[0x0f, 0xab, 0x0a]), Some((0x22000, 4, 3)));
        // lock btr qword [rsi+8], 63; btc dword [rip+10h], 5 (counted from
        // the end, past the constant)
        assert_eq!(decoded(&[0xf0, 0x48, 0x0f, 0xba, 0x76, 8, 63]), Some((0x60008, 8, 7)));
        assert_eq!(decoded(&[0x0f, 0xba, 0x3d, 0x10, 0, 0, 0, 5]), Some((0x7000_0018, 4, 8)));
        // seta byte [rip+5]; movntps [rdi], xmm1
        assert_eq!(decoded(&[0x0f, 0x97, 0x05, 5, 0, 0, 0]), Some((0x7000_000c, 1, 7)));
        assert_eq!(decoded(&[0x0f, 0x2b, 0x0f]), Some((0x70000, 16, 3)));
        // rep stosb and rep movsq to the end of rdi's block; stosd, stosw,
        // movsb once.
        assert_eq!(decoded(&[0xf3, 0xaa]), Some((0x70000, 0x10000, 2)));
        assert_eq!(decoded(&[0xf3, 0x48, 0xa5]), Some((0x70000, 0x10000, 3)));
        assert_eq!(decoded(&[0xab]), Some((0x70000, 4, 1)));
        assert_eq!(decoded(&[0x66, 0xab]), Some((0x70000, 2, 2)));
        assert_eq!(decoded(&[0xa4]), Some((0x70000, 1, 1)));
        // Not these: lock, repne, a byte test, the third form of 0f ba.
        assert_eq!(decoded(&[0xf0, 0xaa]), None);
        assert_eq!(decoded(&[0xf2, 0xaa]), None);
        assert_eq!(decoded(&[0xf6, 0x00, 1]), None);
        assert_eq!(decoded(&[0x0f, 0xba, 0x00, 1]), None);
    }

    /// The registers of [`on_the_processor`]: rax to r15 by number (rsp is
    /// not used) and the flags.
    type State = [u64; 17];

    /// A page for the code (its first half) and the data (its second) of
    /// [`on_the_processor`], one test at a time.
    fn bench() -> (std::sync::MutexGuard<'static, ()>, usize) {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        static PLACE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: fresh memory for code and data.
        let place = *PLACE.get_or_init(|| unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize
        });
        (one, place)
    }

    /// Runs `code` on the processor with the registers of `state`, which it
    /// leaves there.
    fn on_the_processor(place: usize, code: &[u8], state: &mut State) {
        let mut f = Vec::new();
        // push rbx, rbp, rsi, rdi, r12 to r15 (the caller's), rcx (the state)
        f.extend([0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x51]);
        // push qword [rcx+80h] ; popfq
        f.extend([0xff, 0xb1, 0x80, 0, 0, 0, 0x9d]);
        // mov r, [rcx+8*r] for all but rsp, rcx last
        for n in [0u8, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1] {
            f.extend([0x48 | (n >> 3) << 2, 0x8b, 0x41 | (n & 7) << 3, n * 8]);
        }
        f.extend(code);
        // push rax ; pushfq ; mov rax, [rsp+10h] ; pop qword [rax+80h] ; pop qword [rax]
        f.extend([0x50, 0x9c, 0x48, 0x8b, 0x44, 0x24, 0x10, 0x8f, 0x80, 0x80, 0, 0, 0, 0x8f, 0]);
        // mov [rax+8*r], r for all but rax and rsp
        for n in [1u8, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            f.extend([0x48 | (n >> 3) << 2, 0x89, 0x40 | (n & 7) << 3, n * 8]);
        }
        // pop rcx ; pop r15 to r12, rdi, rsi, rbp, rbx ; cld ; ret
        f.extend([0x59, 0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5d, 0x5b, 0xfc, 0xc3]);
        assert!(f.len() <= 2048);
        type F = unsafe extern "system" fn(*mut State);
        // SAFETY: the code above, which keeps to the calling convention, and
        // `code`, which writes nothing but the data half.
        unsafe {
            std::ptr::copy_nonoverlapping(f.as_ptr(), place as *mut u8, f.len());
            let f: F = std::mem::transmute(place);
            f(state);
        }
    }

    /// `code` on the processor and by [`store`] and [`Store::run`], from the
    /// same registers and the same `memory` at the data half of the bench:
    /// the memory, the registers and the flags in `seen` must come out the
    /// same.
    fn alike(code: &[u8], state: State, memory: &[u8], seen: u32) {
        let (_one, place) = bench();
        let data = (place + 2048) as *mut u8;
        let write = |bytes: &[u8]| {
            // SAFETY: the bench's data half.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, bytes.len()) }
        };
        // SAFETY: as above.
        let read = || unsafe { std::slice::from_raw_parts(data, memory.len()) }.to_vec();
        write(memory);
        let mut processor = state;
        on_the_processor(place, code, &mut processor);
        let after = read();
        write(memory);
        let mut c = context();
        for n in (0..16).filter(|&n| n != 4) {
            *general_mut(&mut c, n) = state[n];
        }
        c.EFlags = state[16] as u32;
        let mut padded = code.to_vec();
        padded.resize(16, 0xcc);
        let store = store(&padded, &c).unwrap_or_else(|| panic!("{code:x?}"));
        assert_eq!(store.len, code.len(), "{code:x?}");
        // SAFETY: the bench's data half, where every address of these is.
        assert_eq!(unsafe { store.run(&mut c, store.at) }, Some(code.len()), "{code:x?}");
        assert!(read() == after, "{code:x?}: the memory with {state:x?}");
        for n in (0..16).filter(|&n| n != 4) {
            assert_eq!(general(&c, n), processor[n], "{code:x?}: register {n} with {state:x?}");
        }
        assert_eq!(c.EFlags & seen, processor[16] as u32 & seen, "{code:x?}: the flags with {state:x?}");
    }

    /// Numbers of every kind for the tests: small, at the edges, any.
    fn random(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = *seed;
        v = (v ^ v >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ v >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^= v >> 31;
        match v >> 61 {
            0 => 0,
            1 => v & 1,
            2 => u64::MAX,
            3 => 0x8000_0000_8000_8080 | v & 0x7f,
            _ => v,
        }
    }

    #[test]
    fn more_stores_do_what_the_processor_does() {
        const ARITHMETIC: u32 = CF | PF | AF | ZF | SF | OF;
        let (one, place) = bench();
        let data = place as u64 + 2048;
        drop(one);
        let mut seed = 7;
        let state = |seed: &mut u64| {
            let mut s: State = std::array::from_fn(|_| random(seed));
            // r11 the address, aligned for the locked ones; no direction flag.
            s[11] = data + 128;
            s[16] = 0x202 | (random(seed) as u32 & ARITHMETIC) as u64;
            s
        };
        let memory = |seed: &mut u64| (0..1024).map(|_| random(seed) as u8).collect::<Vec<u8>>();
        let mut codes: Vec<(Vec<u8>, u32)> = Vec::new();
        // adc, sbb [r11], dl/dx/edx/rdx, locked or not; with constants.
        for op in [0x10u8, 0x18] {
            codes.push((vec![0x41, op, 0x13], ARITHMETIC));
            codes.push((vec![0x66, 0x41, op | 1, 0x13], ARITHMETIC));
            codes.push((vec![0x41, op | 1, 0x13], ARITHMETIC));
            codes.push((vec![0xf0, 0x49, op | 1, 0x13], ARITHMETIC));
        }
        for modrm in [0x13u8, 0x1b] {
            for constant in [0u8, 1, 0x7f, 0x80, 0xff] {
                codes.push((vec![0x41, 0x80, modrm, constant], ARITHMETIC));
                codes.push((vec![0xf0, 0x49, 0x83, modrm, constant], ARITHMETIC));
                codes.push((vec![0x66, 0x41, 0x81, modrm, constant, 0x80], ARITHMETIC));
                codes.push((vec![0x41, 0x81, modrm, constant, 0, 0, 0x80], ARITHMETIC));
            }
        }
        // not, neg in all sizes, locked or not.
        for modrm in [0x13u8, 0x1b] {
            let seen = if modrm == 0x13 { 0x8d5 } else { ARITHMETIC };
            codes.push((vec![0x41, 0xf6, modrm], seen));
            codes.push((vec![0x66, 0x41, 0xf7, modrm], seen));
            codes.push((vec![0xf0, 0x41, 0xf7, modrm], seen));
            codes.push((vec![0x49, 0xf7, modrm], seen));
        }
        // bts, btr, btc by a constant, in all sizes, locked or not (the
        // carry flag; ZF as it was).
        for modrm in [0x2bu8, 0x33, 0x3b] {
            for bit in [0u8, 5, 15, 31, 33, 63, 0xff] {
                codes.push((vec![0x66, 0x41, 0x0f, 0xba, modrm, bit], CF | ZF));
                codes.push((vec![0x41, 0x0f, 0xba, modrm, bit], CF | ZF));
                codes.push((vec![0xf0, 0x49, 0x0f, 0xba, modrm, bit], CF | ZF));
            }
        }
        // setcc [r11], every condition: no flag changes.
        for cc in 0x90..=0x9fu8 {
            codes.push((vec![0x41, 0x0f, cc, 0x03], 0x8d5));
        }
        for (code, seen) in &codes {
            for _ in 0..100 {
                alike(code, state(&mut seed), &memory(&mut seed), *seen);
            }
        }
        // bts, btr, btc by rdx, a bit from 512 back to 511 on, which can be
        // in another word than [r11]'s.
        for op in [0xabu8, 0xb3, 0xbb] {
            for code in [vec![0x66, 0x41, 0x0f, op, 0x13], vec![0x41, 0x0f, op, 0x13], vec![0xf0, 0x49, 0x0f, op, 0x13]] {
                for _ in 0..200 {
                    let mut s = state(&mut seed);
                    s[2] = (random(&mut seed) % 1024).wrapping_sub(512);
                    alike(&code, s, &memory(&mut seed), CF | ZF);
                }
            }
        }
        // movs and stos, repeated or not, from rsi in the second half to rdi
        // in the first.
        for code in [
            vec![0xf3, 0xaa],
            vec![0xf3, 0xab],
            vec![0x66, 0xf3, 0xab],
            vec![0xf3, 0x48, 0xab],
            vec![0xaa],
            vec![0x48, 0xab],
            vec![0xf3, 0xa4],
            vec![0xf3, 0xa5],
            vec![0x66, 0xf3, 0xa5],
            vec![0xf3, 0x48, 0xa5],
            vec![0xa4],
            vec![0x48, 0xa5],
        ] {
            for _ in 0..100 {
                let mut s = state(&mut seed);
                s[7] = data + random(&mut seed) % 64;
                s[6] = data + 600 + random(&mut seed) % 64;
                s[1] = 1 + random(&mut seed) % 40;
                alike(&code, s, &memory(&mut seed), 0x8d5);
            }
        }
    }

    /// A repeated store that goes past its block is done to the block's end,
    /// and goes on there; one whose source it overlaps, or that counts down,
    /// is left.
    #[test]
    fn strings_stop_at_the_end_of_the_block() {
        const BLOCK: usize = crate::watch::PAGE;
        let mut c = context();
        let source: Vec<u8> = (0..64u8).collect();
        let mut to = [0u8; 64];
        // rep movsd from the source, 100 of them, 24 bytes before a block ends.
        (c.Rdi, c.Rsi, c.Rcx) = (5 * BLOCK as u64 - 24, source.as_ptr() as u64, 100);
        let store = store(&[0xf3, 0xa5, 0xcc], &c).expect("rep movsd");
        assert_eq!((store.at, store.size, store.len), (5 * BLOCK - 24, 24, 2));
        // SAFETY: our bytes.
        assert_eq!(unsafe { store.run(&mut c, to.as_mut_ptr() as usize) }, Some(0), "not gone past");
        assert_eq!(&to[..24], &source[..24]);
        assert_eq!(to[24], 0);
        assert_eq!((c.Rdi, c.Rsi, c.Rcx), (5 * BLOCK as u64, source.as_ptr() as u64 + 24, 94));
        // rep stosw of 3 to the end: gone past.
        (c.Rdi, c.Rcx, c.Rax) = (5 * BLOCK as u64 - 6, 3, 0x1234);
        let store = super::store(&[0x66, 0xf3, 0xab], &c).expect("rep stosw");
        // SAFETY: as above.
        assert_eq!(unsafe { store.run(&mut c, to.as_mut_ptr() as usize) }, Some(3));
        assert_eq!(&to[..6], &[0x34, 0x12, 0x34, 0x12, 0x34, 0x12]);
        assert_eq!((c.Rdi, c.Rcx), (5 * BLOCK as u64, 0));
        // A dword across the block's end; nothing to do; a copy onto
        // itself; backwards.
        (c.Rdi, c.Rcx) = (5 * BLOCK as u64 - 2, 4);
        assert!(super::store(&[0xf3, 0xab], &c).is_none());
        (c.Rdi, c.Rcx) = (5 * BLOCK as u64, 0);
        assert!(super::store(&[0xf3, 0xab], &c).is_none());
        (c.Rdi, c.Rsi, c.Rcx) = (5 * BLOCK as u64 + 8, 5 * BLOCK as u64, 16);
        assert!(super::store(&[0xf3, 0xa4], &c).is_none());
        (c.Rsi, c.EFlags) = (6 * BLOCK as u64, 0x400);
        assert!(super::store(&[0xf3, 0xa4], &c).is_none());
    }

    /// A context with room for every extended-state feature the system has
    /// on, AVX and AVX-512 marked as used (zeros), and the registers as in
    /// [`decoded`].
    struct Extended {
        _room: Vec<u8>,
        c: *mut CONTEXT,
    }

    impl Extended {
        fn new() -> Extended {
            use windows_sys::Win32::System::Diagnostics::Debug::{
                CONTEXT_FULL_AMD64, CONTEXT_XSTATE_AMD64, GetEnabledXStateFeatures, InitializeContext2, SetXStateFeaturesMask,
            };
            let flags = CONTEXT_FULL_AMD64 | CONTEXT_XSTATE_AMD64;
            // SAFETY: the calls size and fill our buffer.
            unsafe {
                let features = GetEnabledXStateFeatures();
                let (mut c, mut len) = (std::ptr::null_mut(), 0);
                InitializeContext2(std::ptr::null_mut(), flags, &mut c, &mut len, features);
                let mut room = vec![0u8; len as usize];
                assert!(InitializeContext2(room.as_mut_ptr().cast(), flags, &mut c, &mut len, features) != 0);
                assert!(SetXStateFeaturesMask(c, features & (1 << 2 | 7 << 5)) != 0);
                for n in 0..16 {
                    *general_mut(&mut *c, n) = n as u64 * 0x10000;
                }
                (*c).Rip = 0x7000_0000;
                Extended { _room: room, c }
            }
        }

        fn context(&self) -> &CONTEXT {
            // SAFETY: made in `new`, in `_room`.
            unsafe { &*self.c }
        }

        /// Puts `bytes` in vector register `reg`, where the parts of it are
        /// kept.
        fn set(&mut self, reg: usize, bytes: &[u8; 64]) {
            use windows_sys::Win32::System::Diagnostics::Debug::LocateXStateFeature;
            let c = self.c;
            let part = move |feature: u32, at: usize, from: &[u8]| {
                // SAFETY: the context's room for the feature, `len` bytes.
                unsafe {
                    let mut len = 0;
                    let there = LocateXStateFeature(c, feature, &mut len) as *mut u8;
                    assert!(!there.is_null() && len as usize >= at + from.len(), "feature {feature}");
                    std::ptr::copy_nonoverlapping(from.as_ptr(), there.add(at), from.len());
                }
            };
            if reg >= 16 {
                part(7, (reg - 16) * 64, bytes);
                return;
            }
            // SAFETY: as above.
            let x = unsafe { &mut (*c).Anonymous.FltSave.XmmRegisters[reg] };
            x.Low = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"));
            x.High = i64::from_le_bytes(bytes[8..16].try_into().expect("eight bytes"));
            part(2, reg * 16, &bytes[16..32]);
            if is_x86_feature_detected!("avx512f") {
                part(6, reg * 32, &bytes[32..64]);
            }
        }
    }

    impl Extended {
        /// Puts `value` in opmask register `k`.
        fn set_mask(&mut self, k: usize, value: u64) {
            use windows_sys::Win32::System::Diagnostics::Debug::LocateXStateFeature;
            // SAFETY: the context's room for the opmask registers, `len` bytes.
            unsafe {
                let mut len = 0;
                let there = LocateXStateFeature(self.c, 5, &mut len) as *mut u8;
                assert!(!there.is_null() && len as usize >= 64, "opmask registers");
                std::ptr::copy_nonoverlapping(value.to_le_bytes().as_ptr(), there.add(k * 8), 8);
            }
        }
    }

    #[test]
    fn masked_stores_are_told_by_their_bytes() {
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")) {
            return;
        }
        let mut x = Extended::new();
        let pattern: [u8; 64] = std::array::from_fn(|n| n as u8 + 1);
        x.set(1, &pattern);
        // ymm2's dwords 1, 3 and 6 have their top bit set (bytes 7, 15 and
        // 27; as qwords, 0 and 1).
        let mut selector = [0u8; 64];
        selector[7] = 0x80;
        selector[15] = 0x80;
        selector[27] = 0x80;
        x.set(2, &selector);
        x.set_mask(1, 0xf0);
        x.set_mask(2, 1 << 63);
        let told = |code: &[u8]| {
            let mut padded = code.to_vec();
            padded.resize(15, 0xcc);
            store(&padded, x.context())
        };
        let seen = |code: &[u8]| told(code).map(|s| (s.at, s.size, s.len));
        // vmovdqu8 [rcx+r9-20h]{k1}, ymm1 (from the game): bytes 4 to 7.
        assert_eq!(seen(&[0x62, 0xb1, 0x7f, 0x29, 0x7f, 0x4c, 0x09, 0xff]), Some((0x9ffe4, 4, 8)));
        // vmovdqu8 [rax]{k2}, zmm0 (from the game): byte 63.
        assert_eq!(seen(&[0x62, 0xf1, 0x7f, 0x4a, 0x7f, 0x00]), Some((63, 1, 6)));
        // vmovups [rax]{k1}, zmm0: dwords 4 to 7.
        assert_eq!(seen(&[0x62, 0xf1, 0x7c, 0x49, 0x11, 0x00]), Some((16, 16, 6)));
        // vmovdqu64 [rax]{k1}, xmm0: of two qwords none set.
        assert_eq!(seen(&[0x62, 0xf1, 0xfe, 0x09, 0x7f, 0x00]), None);
        // vpmaskmovd [rcx+r9], ymm2, ymm1: dwords 1 to 6 (1, 3 and 6 set);
        // vpmaskmovq [rcx], xmm2, xmm1: qwords 0 and 1.
        assert_eq!(seen(&[0xc4, 0xa2, 0x6d, 0x8e, 0x0c, 0x09]), Some((0xa0004, 24, 6)));
        assert_eq!(seen(&[0xc4, 0xe2, 0xe9, 0x8e, 0x09]), Some((0x10000, 16, 5)));
        // vpextrw [rcx+2], xmm1, 5; pextrw [rcx+3], xmm1, 7
        assert_eq!(seen(&[0xc4, 0xe3, 0x79, 0x15, 0x49, 0x02, 0x05]), Some((0x10002, 2, 7)));
        assert_eq!(seen(&[0x66, 0x0f, 0x3a, 0x15, 0x49, 0x03, 0x07]), Some((0x10003, 2, 7)));
        // Not these: vpextrw with W1, a third register or 256 bits;
        // vpmaskmov with no 66; pextrw with no 66.
        for code in [
            &[0xc4, 0xe3, 0xf9, 0x15, 0x49, 0x02, 0x05][..],
            &[0xc4, 0xe3, 0x71, 0x15, 0x49, 0x02, 0x05],
            &[0xc4, 0xe3, 0x7d, 0x15, 0x49, 0x02, 0x05],
            &[0xc4, 0xa2, 0x6c, 0x8e, 0x0c, 0x09],
            &[0x0f, 0x3a, 0x15, 0x49, 0x03, 0x07],
        ] {
            assert!(told(code).is_none(), "{code:x?}");
        }
        // What is written: the set elements alone, each to its place.
        let mut to = [0u8; 32];
        // (A copy for the registers: these change none.)
        let mut c2 = *x.context();
        for (code, want) in [
            (&[0x62u8, 0xb1, 0x7f, 0x29, 0x7f, 0x4c, 0x09, 0xff][..], vec![5, 6, 7, 8]),
            (&[0xc4, 0xa2, 0x6d, 0x8e, 0x0c, 0x09][..], [&pattern[4..8], &[0; 4], &pattern[12..16], &[0; 8], &pattern[24..28]].concat()),
            (&[0xc4, 0xe3, 0x79, 0x15, 0x49, 0x02, 0x05][..], vec![11, 12]),
        ] {
            to.fill(0);
            let s = told(code).expect("decoded");
            // SAFETY: our bytes.
            assert_eq!(unsafe { s.run(&mut c2, to.as_mut_ptr() as usize) }, Some(code.len()));
            assert_eq!(&to[..want.len()], &want[..], "{code:x?}");
            assert!(to[want.len()..].iter().all(|&b| b == 0), "{code:x?}");
        }
    }

    /// [`decoded`], with a context that has the extended state.
    fn decoded_extended(code: &[u8]) -> Option<(usize, usize, usize)> {
        let x = Extended::new();
        let mut padded = code.to_vec();
        padded.resize(15, 0xcc);
        store(&padded, x.context()).map(|s| (s.at, s.size, s.len))
    }

    #[test]
    fn evex_stores_are_told_by_their_bytes() {
        let wide = is_x86_feature_detected!("avx512f");
        // vmovdqu8 [rcx+r9-60h], ymm1 (from the game: the byte displacement
        // counts 32 bytes)
        assert_eq!(decoded_extended(&[0x62, 0xb1, 0x7f, 0x28, 0x7f, 0x4c, 0x09, 0xfd]), Some((0x9ffa0, 32, 8)));
        // vmovdqa32 [r12+r13*4+40h], xmm9 (EVEX.R, X and B; 16 bytes a
        // displacement step); no extended state needed.
        assert_eq!(decoded(&[0x62, 0x11, 0x7d, 0x08, 0x7f, 0x4c, 0xac, 0x04]), Some((0x40_0040, 16, 8)));
        if wide {
            // vmovdqu64 [rdx+80h], zmm0; vmovups [rip+10h], xmm23 (R')
            assert_eq!(decoded_extended(&[0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x42, 0x02]), Some((0x20080, 64, 7)));
            assert_eq!(decoded_extended(&[0x62, 0xe1, 0x7c, 0x08, 0x11, 0x3d, 0x10, 0, 0, 0]), Some((0x7000_001a, 16, 10)));
        }
        // Not these: a mask with no element set (k1 is 0), zeroing,
        // broadcast, a third register, the 0F38 map, vmovups with W1,
        // vmovss, L'L 11, lock or 66 before it, a mask on vmovntps.
        for code in [
            [0x62, 0xf1, 0x7c, 0x09, 0x11, 0x00],
            [0x62, 0xf1, 0x7c, 0x09, 0x2b, 0x00],
            [0x62, 0xf1, 0x7c, 0x88, 0x11, 0x00],
            [0x62, 0xf1, 0x7c, 0x18, 0x11, 0x00],
            [0x62, 0xf1, 0x74, 0x08, 0x11, 0x00],
            [0x62, 0xf2, 0x7d, 0x08, 0x7f, 0x00],
            [0x62, 0xf1, 0xfc, 0x08, 0x11, 0x00],
            [0x62, 0xf1, 0x7e, 0x08, 0x11, 0x00],
            [0x62, 0xf1, 0x7c, 0x68, 0x11, 0x00],
            [0xf0, 0x62, 0xf1, 0x7c, 0x08, 0x11],
            [0x66, 0x62, 0xf1, 0x7c, 0x08, 0x11],
        ] {
            assert_eq!(decoded_extended(&code), None, "{code:x?}");
        }
    }

    /// The bytes of a register come from where the context keeps its parts.
    #[test]
    fn evex_stores_take_the_register_from_the_context() {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut x = Extended::new();
        let pattern: [u8; 64] = std::array::from_fn(|n| n as u8 ^ 0x5a);
        x.set(3, &pattern);
        x.set(23, &pattern.map(|b| !b));
        let mut c = *x.context();
        let mut to = [0u8; 64];
        // vmovdqu64 [rdx], zmm3; vmovdqu32 [rdx], ymm23
        for (code, want) in [
            (&[0x62u8, 0xf1, 0xfe, 0x48, 0x7f, 0x1a][..], pattern.to_vec()),
            (&[0x62, 0xe1, 0x7e, 0x28, 0x7f, 0x3a][..], pattern.map(|b| !b)[..32].to_vec()),
        ] {
            let mut padded = code.to_vec();
            padded.resize(15, 0xcc);
            let store = store(&padded, x.context()).unwrap_or_else(|| panic!("{code:x?}"));
            // SAFETY: our bytes.
            assert_eq!(unsafe { store.run(&mut c, to.as_mut_ptr() as usize) }, Some(code.len()));
            assert_eq!(&to[..want.len()], &want[..], "{code:x?}");
        }
    }

    /// What the processor stores, against what [`store`] and [`Store::run`]
    /// make of the context the system gives a handler: the same code runs
    /// once to memory that can be written, once to memory that cannot,
    /// whose fault a handler of the test's takes and puts into a mirror. (So
    /// this also shows that the AVX-512 registers are in such a context.)
    #[test]
    fn evex_stores_do_what_the_processor_does() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
        };
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")) {
            eprintln!("no AVX-512 here: not tried");
            return;
        }
        const PAGE: usize = 4096;
        // The page that cannot be written, its mirror, and what the handler
        // did: the store's size, 0 if it did not, `usize::MAX` if it was
        // not asked.
        static GUARDED: AtomicUsize = AtomicUsize::new(0);
        static MIRROR: AtomicUsize = AtomicUsize::new(0);
        static SEEN: AtomicUsize = AtomicUsize::new(usize::MAX);
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: the exception being dispatched.
            let (r, c) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
            let guarded = GUARDED.load(SeqCst);
            if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION
                || r.NumberParameters < 2
                || r.ExceptionInformation[0] != 1
                || !(guarded..guarded + PAGE).contains(&r.ExceptionInformation[1])
            {
                return 0;
            }
            let at = r.ExceptionInformation[1];
            // SAFETY: the test's code page.
            let code = unsafe { std::slice::from_raw_parts(c.Rip as *const u8, 16) };
            let done = store(code, c)
                .filter(|s| (s.at..s.at + s.size).contains(&at) && s.at >= guarded && s.at + s.size <= guarded + PAGE)
                .and_then(|s| {
                    // SAFETY: the mirror's bytes for the store's.
                    let advance = unsafe { s.run(c, s.at - guarded + MIRROR.load(SeqCst)) }?;
                    Some((s.size, advance))
                });
            if let Some((size, advance)) = done {
                SEEN.store(size, SeqCst);
                c.Rip += advance as u64;
            } else {
                SEEN.store(0, SeqCst);
                let mut old = 0;
                // SAFETY: the test's page: the store goes through, and the
                // test fails.
                unsafe { VirtualProtect(guarded as *const _, PAGE, PAGE_READWRITE, &mut old) };
            }
            -1
        }
        struct Handler(*mut std::ffi::c_void);
        impl Drop for Handler {
            fn drop(&mut self) {
                // SAFETY: ours.
                unsafe { RemoveVectoredExceptionHandler(self.0) };
            }
        }
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // Code, memory that can be written, memory that cannot, its mirror.
        // SAFETY: fresh memory, the first page made executable.
        let place = unsafe {
            let place = VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            let mut old = 0;
            assert!(place != 0 && VirtualProtect(place as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut old) != 0);
            place
        };
        let (code, open, guarded, mirror) = (place, place + PAGE, place + 2 * PAGE, place + 3 * PAGE);
        GUARDED.store(guarded, SeqCst);
        MIRROR.store(mirror, SeqCst);
        // SAFETY: a function of ours.
        let _handler = Handler(unsafe { AddVectoredExceptionHandler(1, Some(handler)) });
        // vmovdqu64 zmm1, [rcx] ; vmovdqu64 zmm17, [rcx+40h] ; vmovdqu64 zmm25, [rcx+80h]
        // mov rcx, rdx ; mov r9, r8 (the address and the index)
        let before = [
            0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x09, 0x62, 0xe1, 0xfe, 0x48, 0x6f, 0x49, 0x01, 0x62, 0x61, 0xfe, 0x48, 0x6f, 0x49, 0x02,
            0x48, 0x89, 0xd1, 0x4d, 0x89, 0xc1,
        ];
        // kmovq k1, [rcx+0c0h] ; kmovq k2, [rcx+0c8h] ; vmovdqu64 zmm2, [rcx+100h] (before the moves above)
        let masks = [0xc4, 0xe1, 0xf8, 0x90, 0x89, 0xc0, 0, 0, 0, 0xc4, 0xe1, 0xf8, 0x90, 0x91, 0xc8, 0, 0, 0, 0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x51, 0x04];
        let before = [&before[..20], &masks[..], &before[20..]].concat();
        // vzeroupper ; ret
        let after = [0xc5, 0xf8, 0x77, 0xc3];
        // The stores, with rcx 256 bytes into a page and r9 64; where a
        // RIP-relative one's displacement is (its last four bytes), which is
        // made to reach 64 bytes into the page.
        // What decides which elements are written: nothing (the whole
        // store), k1, k2, or the top bits of zmm2's elements (vpmaskmov).
        #[derive(Clone, Copy, PartialEq)]
        enum Mask {
            Whole,
            K1,
            K2,
            Top,
        }
        use Mask::{K1, K2, Top, Whole};
        // The store, its length, its element, its mask, whether RIP-relative.
        let cases: [(&[u8], usize, usize, Mask, bool); 20] = [
            // vmovdqu8 [rcx+r9-60h], ymm1 (from the game)
            (&[0x62, 0xb1, 0x7f, 0x28, 0x7f, 0x4c, 0x09, 0xfd], 32, 1, Whole, false),
            // vmovdqu64 [rcx+80h], zmm1
            (&[0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x49, 0x02], 64, 8, Whole, false),
            // vmovdqu16 [rcx+r9*2+20h], xmm17
            (&[0x62, 0xa1, 0xff, 0x08, 0x7f, 0x4c, 0x49, 0x02], 16, 2, Whole, false),
            // vmovaps [rcx], zmm25
            (&[0x62, 0x61, 0x7c, 0x48, 0x29, 0x09], 64, 4, Whole, false),
            // vmovntdq [rcx+40h], ymm25
            (&[0x62, 0x61, 0x7d, 0x28, 0xe7, 0x49, 0x02], 32, 4, Whole, false),
            // vmovupd [rip+disp32], zmm17
            (&[0x62, 0xe1, 0xfd, 0x48, 0x11, 0x0d, 0, 0, 0, 0], 64, 8, Whole, true),
            // vmovntps [rcx+r9*8], xmm1
            (&[0x62, 0xb1, 0x7c, 0x08, 0x2b, 0x0c, 0xc9], 16, 4, Whole, false),
            // vmovdqu32 [rcx+r9-10h], xmm1
            (&[0x62, 0xb1, 0x7e, 0x08, 0x7f, 0x4c, 0x09, 0xff], 16, 4, Whole, false),
            // vmovdqa64 [rcx+r9*4-100h], zmm1
            (&[0x62, 0xb1, 0xfd, 0x48, 0x7f, 0x4c, 0x89, 0xfc], 64, 8, Whole, false),
            // vmovdqu8 [rcx+r9-20h]{k1}, ymm1 (from the game)
            (&[0x62, 0xb1, 0x7f, 0x29, 0x7f, 0x4c, 0x09, 0xff], 32, 1, K1, false),
            // vmovdqu8 [rcx]{k2}, zmm1 (the game's, on rcx and zmm1)
            (&[0x62, 0xf1, 0x7f, 0x4a, 0x7f, 0x09], 64, 1, K2, false),
            // vmovdqu16 [rcx+r9*2+20h]{k1}, xmm17
            (&[0x62, 0xa1, 0xff, 0x09, 0x7f, 0x4c, 0x49, 0x02], 16, 2, K1, false),
            // vmovaps [rcx]{k2}, zmm25
            (&[0x62, 0x61, 0x7c, 0x4a, 0x29, 0x09], 64, 4, K2, false),
            // vmovupd [rip+disp32]{k1}, zmm17
            (&[0x62, 0xe1, 0xfd, 0x49, 0x11, 0x0d, 0, 0, 0, 0], 64, 8, K1, true),
            // vmovdqu32 [rcx+r9-10h]{k2}, xmm1
            (&[0x62, 0xb1, 0x7e, 0x0a, 0x7f, 0x4c, 0x09, 0xff], 16, 4, K2, false),
            // vmovdqa64 [rcx+r9*4-100h]{k1}, zmm1
            (&[0x62, 0xb1, 0xfd, 0x49, 0x7f, 0x4c, 0x89, 0xfc], 64, 8, K1, false),
            // vpmaskmovd [rcx+r9], ymm2, ymm1; vpmaskmovq [rcx], xmm2, xmm1
            (&[0xc4, 0xa2, 0x6d, 0x8e, 0x0c, 0x09], 32, 4, Top, false),
            (&[0xc4, 0xe2, 0xe9, 0x8e, 0x09], 16, 8, Top, false),
            // vpextrw [rcx+2], xmm1, 5; pextrw [rcx+3], xmm1, 7
            (&[0xc4, 0xe3, 0x79, 0x15, 0x49, 0x02, 0x05], 2, 2, Whole, false),
            (&[0x66, 0x0f, 0x3a, 0x15, 0x49, 0x03, 0x07], 2, 2, Whole, false),
        ];
        type F = unsafe extern "system" fn(*const u8, usize, usize);
        let mut seed = 11;
        for (store_code, length, element, mask, on_rip) in cases {
            for _ in 0..40 {
                // zmm1, zmm17, zmm25; k1, k2; zmm2.
                let values: Vec<u8> = (0..320).map(|_| random(&mut seed) as u8).collect();
                // What the handler is to see: the bytes from the first set
                // element to the end of the last, or no fault.
                let count = length / element;
                let set = match mask {
                    Whole => u64::MAX,
                    K1 | K2 => {
                        let at = if mask == K1 { 192 } else { 200 };
                        u64::from_le_bytes(values[at..at + 8].try_into().expect("eight bytes"))
                    }
                    Top => (0..count).filter(|i| values[256 + (i + 1) * element - 1] & 0x80 != 0).fold(0, |m, i| m | 1 << i),
                } & if count == 64 { u64::MAX } else { (1 << count) - 1 };
                let size = if set == 0 {
                    usize::MAX
                } else {
                    (64 - set.leading_zeros() as usize - set.trailing_zeros() as usize) * element
                };                let memory: Vec<u8> = (0..PAGE).map(|_| random(&mut seed) as u8).collect();
                // The code for a page: the RIP-relative one made to reach it.
                let write_code = |page: usize| {
                    let mut f = before.to_vec();
                    f.extend(store_code);
                    if on_rip {
                        let end = code + f.len();
                        let disp = ((page + 64) as i64 - end as i64) as i32;
                        let n = f.len();
                        f[n - 4..].copy_from_slice(&disp.to_le_bytes());
                    }
                    f.extend(after);
                    // SAFETY: the code page.
                    unsafe { std::ptr::copy_nonoverlapping(f.as_ptr(), code as *mut u8, f.len()) };
                };
                // SAFETY (all): the test's pages and code.
                unsafe {
                    let mut old = 0;
                    VirtualProtect(guarded as *const _, PAGE, PAGE_READWRITE, &mut old);
                    for page in [open, guarded, mirror] {
                        std::ptr::copy_nonoverlapping(memory.as_ptr(), page as *mut u8, PAGE);
                    }
                    assert!(VirtualProtect(guarded as *const _, PAGE, PAGE_READONLY, &mut old) != 0);
                    let f: F = std::mem::transmute(code);
                    write_code(open);
                    f(values.as_ptr(), open + 256, 64);
                    write_code(guarded);
                    SEEN.store(usize::MAX, SeqCst);
                    f(values.as_ptr(), guarded + 256, 64);
                    assert_eq!(SEEN.load(SeqCst), size, "{store_code:x?}");
                    let (processor, ours) = (
                        std::slice::from_raw_parts(open as *const u8, PAGE),
                        std::slice::from_raw_parts(mirror as *const u8, PAGE),
                    );
                    assert!(processor == ours, "{store_code:x?}: the memory");
                    assert!(std::slice::from_raw_parts(guarded as *const u8, PAGE) == &memory[..], "{store_code:x?}: written");
                }
            }
        }
    }
}
