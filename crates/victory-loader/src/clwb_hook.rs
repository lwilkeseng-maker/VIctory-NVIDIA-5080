//! The title's write-back loops (`clwb_sites`) changed at load into a jump to code of ours
//! (`VICTORY_CLWB_HOOK=1`; off by default): a `ud2` per loop costs an exception, about a
//! microsecond, and the title runs ~3,990 of them a frame (run 78), ~4 ms of its threads' time.
//!
//! The code ([`stub`]) runs the loop as the title's does, a line a pass, without the write-back
//! itself: on the PC the memory is ordinary cached memory that our copies read through the same
//! caches, and the card reads system memory coherently, so there is nothing to write back. Every
//! register and the flags come out as the loop leaves them: its own `add`, `cmp` and `jbe` are
//! run, on the same registers. Then, once a loop, our function is called with the place, the
//! loop's first address and where it ended (`clwb_sites::hooked`), with everything a call may
//! change kept around it: the general registers a call may change, the flags, and the vector
//! registers whole (with AVX the title's code keeps values in their upper halves, and a call
//! that ends with `vzeroupper` clears those). The stack is aligned for the call there.
//!
//! The jump takes the place of the loop's first five bytes; the rest of the loop becomes `int3`.
//! Nothing but the loop's own `jbe` goes to an instruction inside it (its shape says so: the
//! jump back is to its first byte), and nothing of the title runs while the loader changes it.
//! A loop whose limit is the stack pointer is left alone (the code pushes the base first).

/// Bytes the code keeps on the stack for the vector registers: sixteen of 32 bytes with AVX,
/// else the six of 16 a call may change (`xmm6`-`xmm15` are kept by the callee).
fn vector_bytes(avx: bool) -> u32 {
    if avx { 16 * 32 } else { 6 * 16 }
}

/// A store (`load` false) or load of vector register `n` at `[rsp + at]`: `vmovdqu` of all 32
/// bytes with AVX, `movdqu` of 16 without.
fn vector_move(out: &mut Vec<u8>, n: u8, at: u32, avx: bool, load: bool) {
    let op = if load { 0x6f } else { 0x7f };
    if avx {
        // VEX (two bytes): R inverted, vvvv 1111, L 1 (256 bits), pp F3.
        out.extend([0xc5, if n < 8 { 0xfe } else { 0x7e }, op]);
    } else {
        out.push(0xf3);
        if n >= 8 {
            out.push(0x44);
        }
        out.extend([0x0f, op]);
    }
    // [rsp + disp32]
    out.extend([0x84 | (n & 7) << 3, 0x24]);
    out.extend(at.to_le_bytes());
}

/// The code at `stub` for the write-back loop at the start of `code` (at address `at`): the
/// loop without its write-backs, then a call of `entry(site, first base, last base)` (Windows'
/// calling convention), then back to the instruction after the loop. `None` if `code` begins
/// with no such loop, its limit is the stack pointer, or the way back is out of reach.
pub(crate) fn stub(code: &[u8], at: usize, stub: usize, site: usize, entry: usize, avx: bool) -> Option<Vec<u8>> {
    let pass = crate::crash::flush_loop(code)?;
    let (base, limit) = (pass.base, pass.limit);
    if limit == 4 || base == 4 || base == 5 {
        return None;
    }
    let rex_b = |r: u8| if r >= 8 { Some(0x41) } else { None };
    let mut out = Vec::with_capacity(160 + 2 * 9 * 16);
    // push base: the first address, for the call.
    out.extend(rex_b(base));
    out.push(0x50 | base & 7);
    // top: add base, 0x40 ; cmp base, limit (the loop's own) ; jbe top
    let top = out.len();
    out.extend([0x48 | base >> 3, 0x83, 0xc0 | base & 7, 0x40]);
    out.extend(code.get(pass.len - 5..pass.len - 2)?);
    let back = i8::try_from(top as i64 - (out.len() as i64 + 2)).ok()?;
    out.extend([0x76, back as u8]);
    // The flags as the loop leaves them, and a frame: rbp = the stack here.
    out.push(0x9c); // pushfq
    out.push(0x55); // push rbp
    out.extend([0x48, 0x89, 0xe5]); // mov rbp, rsp
    // What a call may change: rax, rcx, rdx, r8-r11 (at rbp-8 .. rbp-56).
    out.extend([0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]);
    // mov r8, base: where the loop ended (base is as the loop left it still).
    out.extend([0x49 | (base >> 3) << 2, 0x89, 0xc0 | (base & 7) << 3]);
    // and rsp, -32 ; sub rsp, 32 + the vector registers (32 bytes for the callee's use).
    out.extend([0x48, 0x83, 0xe4, 0xe0]);
    out.extend([0x48, 0x81, 0xec]);
    out.extend((32 + vector_bytes(avx)).to_le_bytes());
    let (size, count) = if avx { (32, 16) } else { (16, 6) };
    for n in 0..count {
        vector_move(&mut out, n, 32 + u32::from(n) * size, avx, false);
    }
    out.extend([0x48, 0x8b, 0x55, 0x10]); // mov rdx, [rbp+16]: the first base
    out.extend([0x48, 0xb9]); // mov rcx, site
    out.extend((site as u64).to_le_bytes());
    out.extend([0x48, 0xb8]); // mov rax, entry
    out.extend((entry as u64).to_le_bytes());
    out.extend([0xff, 0xd0]); // call rax
    for n in 0..count {
        vector_move(&mut out, n, 32 + u32::from(n) * size, avx, true);
    }
    out.extend([0x48, 0x8d, 0x65, 0xc8]); // lea rsp, [rbp-56]
    out.extend([0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]); // pop r11 .. rax
    out.push(0x5d); // pop rbp
    out.push(0x9d); // popfq
    out.extend([0x48, 0x8d, 0x64, 0x24, 0x08]); // lea rsp, [rsp+8]: the first base (no flag changes)
    out.extend(crate::console_insn::jump(stub + out.len(), at + pass.len)?);
    Some(out)
}

/// What takes the place of the loop of `len` bytes at `at`: a jump to `stub`, then `int3`.
pub(crate) fn patch_bytes(at: usize, len: usize, stub: usize) -> Option<Vec<u8>> {
    let mut out = crate::console_insn::jump(at, stub)?.to_vec();
    if len < out.len() {
        return None;
    }
    out.resize(len, 0xcc);
    Some(out)
}

/// Room for code near the title's: where, and the bytes used.
pub(crate) type Room = Option<(usize, usize)>;

/// Changes the write-back loop at `at` (image offset `site`) into a jump to code of ours that
/// calls `entry`, taking room from `room` (made near `at` when it has none, or none in reach):
/// whether it did. Nothing is changed if the bytes there are no such loop.
///
/// # Safety
/// `at` is in mapped code that no thread runs, and stays mapped.
pub(crate) unsafe fn hook(at: usize, site: usize, entry: usize, room: &mut Room) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: the loop's bytes, which lie in the mapped code (by the caller; a loop is 14 bytes
    // at most, and the scanner found it whole there).
    let code: [u8; 14] = unsafe { std::ptr::read_unaligned(at as *const _) };
    let Some(pass) = crate::crash::flush_loop(&code) else {
        return false;
    };
    let avx = std::is_x86_feature_detected!("avx");
    for _ in 0..2 {
        let (place, used) = match *room {
            Some(r) if crate::console_insn::jump(at, r.0 + r.1).is_some() => r,
            _ => {
                let Some(place) = crate::console_insn::near(at) else {
                    return false;
                };
                *room = Some((place, 0));
                (place, 0)
            }
        };
        let to = place + used;
        let (Some(body), Some(patch)) = (stub(&code, at, to, site, entry, avx), patch_bytes(at, pass.len, to)) else {
            return false;
        };
        if used + body.len() > crate::console_insn::STUBS_LEN {
            *room = None;
            continue;
        }
        let mut old = 0;
        // SAFETY: our own code memory, which nothing runs yet; then the title's loop, whose
        // page is made writable for it and put back, and which nothing runs either.
        unsafe {
            std::ptr::copy_nonoverlapping(body.as_ptr(), to as *mut u8, body.len());
            FlushInstructionCache(GetCurrentProcess(), to as *const _, body.len());
            if VirtualProtect(at as *const _, patch.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return false;
            }
            std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
            VirtualProtect(at as *const _, patch.len(), old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, patch.len());
        }
        *room = Some((place, used + body.len().next_multiple_of(16)));
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// clwb [rax]; add rax, 0x40; cmp rax, rcx; jbe top (the title's, at 0x532f1b0).
    const CLWB_RAX: [u8; 13] = [0x66, 0x0f, 0xae, 0x30, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc8, 0x76, 0xf3];
    /// clwb [r8]; add r8, 0x40; cmp r8, r9; jbe top (the title's, at 0x50f75f5).
    const CLWB_R8: [u8; 14] = [0x66, 0x41, 0x0f, 0xae, 0x30, 0x49, 0x83, 0xc0, 0x40, 0x4d, 0x39, 0xc8, 0x76, 0xf2];
    /// clwb [rdx]; add rdx, 0x40; cmp rdx, rsi; jbe top.
    const CLWB_RDX: [u8; 13] = [0x66, 0x0f, 0xae, 0x32, 0x48, 0x83, 0xc2, 0x40, 0x48, 0x39, 0xf2, 0x76, 0xf3];
    /// clwb [r11]; add r11, 0x40; cmp r11, r10; jbe top.
    const CLWB_R11: [u8; 14] = [0x66, 0x41, 0x0f, 0xae, 0x33, 0x49, 0x83, 0xc3, 0x40, 0x4d, 0x39, 0xd3, 0x76, 0xf2];
    /// clwb [rdi]; add rdi, 0x40; cmp rdi, rbx; jbe top (both kept by a callee).
    const CLWB_RDI: [u8; 13] = [0x66, 0x0f, 0xae, 0x37, 0x48, 0x83, 0xc7, 0x40, 0x48, 0x39, 0xdf, 0x76, 0xf3];
    /// clwb [rcx]; add rcx, 0x40; cmp rcx, rsp; jbe top: the limit is the stack pointer.
    const CLWB_RSP: [u8; 13] = [0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xe1, 0x76, 0xf3];

    #[test]
    fn the_code_for_a_loop() {
        let at = 0x1_4000_0000usize;
        let to = at + 0x10_0000;
        let body = stub(&CLWB_R8, at, to, 0x50f75f5, 0x7ff6_1234_5678, true).unwrap();
        // push r8 ; add r8, 0x40 ; cmp r8, r9 ; jbe -9 ; pushfq ; push rbp ; mov rbp, rsp
        assert_eq!(&body[..16], [0x41, 0x50, 0x49, 0x83, 0xc0, 0x40, 0x4d, 0x39, 0xc8, 0x76, 0xf7, 0x9c, 0x55, 0x48, 0x89, 0xe5]);
        // mov r8, r8 after the seven pushes.
        assert_eq!(&body[27..30], [0x4d, 0x89, 0xc0]);
        // The place and our function, as constants.
        let find = |v: u64| body.windows(8).position(|w| w == v.to_le_bytes()).unwrap();
        assert_eq!(&body[find(0x50f75f5) - 2..][..2], [0x48, 0xb9]);
        assert_eq!(&body[find(0x7ff6_1234_5678) - 2..][..2], [0x48, 0xb8]);
        // Back to the instruction after the loop.
        let n = body.len();
        assert_eq!(body[n - 5], 0xe9);
        let rel = i32::from_le_bytes(body[n - 4..].try_into().unwrap()) as i64;
        assert_eq!((to + n) as i64 + rel, (at + CLWB_R8.len()) as i64);
        // rdi is pushed and compared as it is; rax's form without a prefix.
        let body = stub(&CLWB_RDI, at, to, 1, 2, false).unwrap();
        assert_eq!(&body[..9], [0x57, 0x48, 0x83, 0xc7, 0x40, 0x48, 0x39, 0xdf, 0x76]);
        assert_eq!(stub(&CLWB_RAX, at, to, 1, 2, false).unwrap()[0], 0x50);
        // Not a loop, the stack pointer as the limit, the way back out of reach.
        assert!(stub(&CLWB_RAX[..12], at, to, 1, 2, true).is_none());
        assert!(stub(&CLWB_RSP, at, to, 1, 2, true).is_none());
        assert!(stub(&CLWB_RAX, at, at + (3 << 30), 1, 2, true).is_none());
        // The jump in the loop's place, the rest int3.
        let patch = patch_bytes(at, 13, to).unwrap();
        assert_eq!(patch.len(), 13);
        assert_eq!(patch[0], 0xe9);
        assert_eq!(i32::from_le_bytes(patch[1..5].try_into().unwrap()) as i64, (to - at - 5) as i64);
        assert!(patch[5..].iter().all(|&b| b == 0xcc));
        assert!(patch_bytes(at, 4, to).is_none());
    }

    /// The registers, flags and vector registers code is run with and leaves.
    #[repr(C, align(32))]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct State {
        gpr: [u64; 16],
        flags: u64,
        pad: [u64; 3],
        ymm: [[u64; 4]; 16],
    }

    /// Code that loads `State` (pointer in rcx), runs `body`, and stores the state it leaves
    /// (rsp as `body` leaves it); the registers a callee keeps are kept. Where `body` starts.
    fn harness(body: &[u8]) -> (Vec<u8>, usize) {
        let mut c: Vec<u8> = vec![0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57];
        c.extend([0x48, 0x81, 0xec, 168, 0, 0, 0]); // sub rsp, 168
        for k in 0..10u8 {
            // movdqu [rsp + 16k], xmm(6+k) (disp32)
            let n = 6 + k;
            c.push(0xf3);
            if n >= 8 {
                c.push(0x44);
            }
            c.extend([0x0f, 0x7f, 0x84 | (n & 7) << 3, 0x24]);
            c.extend((16 * u32::from(k)).to_le_bytes());
        }
        c.push(0x51); // push rcx
        c.extend([0x48, 0x89, 0xc8]); // mov rax, rcx
        for n in 0..16u8 {
            // vmovdqu ymm(n), [rax + 160 + 32n]
            c.extend([0xc5, if n < 8 { 0xfe } else { 0x7e }, 0x6f, 0x80 | (n & 7) << 3]);
            c.extend((160 + 32 * u32::from(n)).to_le_bytes());
        }
        c.extend([0xff, 0xb0, 128, 0, 0, 0, 0x9d]); // push qword [rax+128] ; popfq
        for n in (1..16u8).rev().filter(|&n| n != 4) {
            // mov reg(n), [rax + 8n]
            c.extend([0x48 | (n >> 3) << 2, 0x8b, 0x40 | (n & 7) << 3, 8 * n]);
        }
        c.extend([0x48, 0x8b, 0x00]); // mov rax, [rax]
        let at = c.len();
        c.extend(body);
        c.push(0x50); // push rax
        c.extend([0x48, 0x8b, 0x44, 0x24, 0x08]); // mov rax, [rsp+8]
        for n in 1..16u8 {
            // mov [rax + 8n], reg(n)  (rsp as it is now, one push further)
            c.extend([0x48 | (n >> 3) << 2, 0x89, 0x40 | (n & 7) << 3, 8 * n]);
        }
        c.extend([0x59, 0x48, 0x89, 0x08]); // pop rcx ; mov [rax], rcx
        c.extend([0x9c, 0x59, 0x48, 0x89, 0x88, 128, 0, 0, 0]); // pushfq ; pop rcx ; mov [rax+128], rcx
        for n in 0..16u8 {
            c.extend([0xc5, if n < 8 { 0xfe } else { 0x7e }, 0x7f, 0x80 | (n & 7) << 3]);
            c.extend((160 + 32 * u32::from(n)).to_le_bytes());
        }
        c.push(0x59); // pop rcx
        for k in 0..10u8 {
            let n = 6 + k;
            c.push(0xf3);
            if n >= 8 {
                c.push(0x44);
            }
            c.extend([0x0f, 0x6f, 0x84 | (n & 7) << 3, 0x24]);
            c.extend((16 * u32::from(k)).to_le_bytes());
        }
        c.extend([0x48, 0x81, 0xc4, 168, 0, 0, 0]); // add rsp, 168
        c.extend([0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5d, 0x5b]);
        c.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
        (c, at)
    }

    /// What the test's function was called with last, and how often.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static CALLED: Mutex<(usize, u64, u64)> = Mutex::new((0, 0, 0));

    /// Stands for our function: notes the call, and spoils every register and flag a call may.
    extern "system" fn spoiler(site: usize, first: u64, last: u64) {
        *CALLED.lock().unwrap() = (site, first, last);
        CALLS.fetch_add(1, Relaxed);
        // SAFETY: only registers a call may change, said so.
        unsafe {
            std::arch::asm!(
                "vpcmpeqd ymm0, ymm0, ymm0",
                "vpcmpeqd ymm5, ymm5, ymm5",
                "vzeroupper",
                "mov rax, -1",
                "mov rcx, -1",
                "mov rdx, -1",
                "mov r8, -1",
                "mov r9, -1",
                "mov r10, -1",
                "mov r11, -1",
                "xor eax, eax",
                "std",
                "cld",
                clobber_abi("system"),
            );
        }
    }

    fn has_clwb() -> bool {
        // CPUID leaf 7: EBX bit 24 (leaf 7 asked only if there).
        std::arch::x86_64::__cpuid(0).eax >= 7 && std::arch::x86_64::__cpuid_count(7, 0).ebx >> 24 & 1 != 0
    }

    /// Each loop run as it is (with its write-backs, where the processor has `clwb`) and as
    /// changed: the same registers, flags, vector registers and stack after it, one call with
    /// the place and the loop's first and last base, for several registers, from aligned and
    /// unaligned bases, and with the limit below the base (one pass).
    #[test]
    fn a_hooked_loop_leaves_what_the_loop_leaves() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        // (The harness itself loads and stores the vector registers with AVX.)
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let clwb = has_clwb();
        let memory = vec![0u8; 0x4000];
        let buffer = (memory.as_ptr() as u64 + 63) & !63;
        for (code, base, limit) in [
            (&CLWB_RAX[..], 0, 1),
            (&CLWB_R8[..], 8, 9),
            (&CLWB_RDX[..], 2, 6),
            (&CLWB_R11[..], 11, 10),
            (&CLWB_RDI[..], 7, 3),
        ] {
            let (program, at) = harness(code);
            for (first, last) in [(0u64, 0xfc0u64), (0x10, 0x1000), (0x7, 0x47), (0x100, 0x40), (0x200, 0x200)] {
                // SAFETY: fresh memory for code, run as the harness's own; the loop's lines lie
                // inside `memory`.
                unsafe {
                    let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                    assert_ne!(place, 0);
                    let (plain, changed) = (place, place + 0x8000);
                    std::ptr::copy_nonoverlapping(program.as_ptr(), plain as *mut u8, program.len());
                    std::ptr::copy_nonoverlapping(program.as_ptr(), changed as *mut u8, program.len());
                    let mut room: Room = None;
                    assert!(hook(changed + at, 0x4e4b680, spoiler as extern "system" fn(usize, u64, u64) as usize, &mut room), "{code:02x?}");
                    assert_eq!(std::ptr::read((changed + at) as *const u8), 0xe9);
                    let mut start = State { gpr: [0; 16], flags: 0x202 | 0x8d5, pad: [0; 3], ymm: [[0; 4]; 16] };
                    for (n, r) in start.gpr.iter_mut().enumerate() {
                        *r = 0x1111_0000_0000_0000u64.wrapping_mul(n as u64 + 1) + n as u64;
                    }
                    for (n, y) in start.ymm.iter_mut().enumerate() {
                        *y = [n as u64, !(n as u64), 0xdead_0000 + n as u64, 0xbeef_0000 << n];
                    }
                    start.gpr[base] = buffer + first;
                    start.gpr[limit] = buffer + last;
                    type F = unsafe extern "system" fn(*mut State);
                    let calls = CALLS.load(Relaxed);
                    let mut got = start;
                    std::mem::transmute::<usize, F>(changed)(&mut got);
                    assert_eq!(CALLS.load(Relaxed), calls + 1);
                    let end = crate::crash::clwb_loop_end(buffer + first, buffer + last).unwrap();
                    assert_eq!(*CALLED.lock().unwrap(), (0x4e4b680, buffer + first, end), "{code:02x?}");
                    // As the loop leaves them, by the model of `crash.rs`.
                    let mut want = start;
                    want.gpr[base] = end;
                    want.gpr[4] = got.gpr[4];
                    want.flags = start.flags & !u64::from(crate::crash::CMP_FLAGS)
                        | u64::from(crate::crash::cmp_flags(end, buffer + last));
                    assert_eq!(got, want, "{code:02x?} {first:#x}..{last:#x}");
                    // And as the processor runs it, write-backs and all.
                    if clwb {
                        let mut native = start;
                        std::mem::transmute::<usize, F>(plain)(&mut native);
                        assert_eq!(got, native, "{code:02x?} {first:#x}..{last:#x}");
                    }
                }
            }
        }
        drop(memory);
    }
}
