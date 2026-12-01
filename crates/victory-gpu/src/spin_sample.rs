//! A measurement (`VICTORY_SPIN_SAMPLE=<first>-<past>`, offsets in the title's image, hexadecimal;
//! diagnostics builds): what the title's threads wait for in one of its own waiting loops. The
//! title's main thread was seen (run 84's profile) to spend most of its time in a loop at
//! `+0x4fb0bd7` that watches a word with `monitorx`/`mwaitx`, yields to Windows between looks, and
//! goes on once the word has reached a value: a label of some kind, written by another thread or
//! by the card through us.
//!
//! A thread of ours looks at every thread of the process once a second and, at the threads found
//! in the range, every 20 ms: each is stopped for as long as it takes to read its registers. Where
//! it is in the range, the address it watches (`rdi`), the value it waits for (`rsi`), what is
//! there now, and the census's class of the address are counted. Nothing is allocated, and no
//! lock is taken, while a thread is stopped. Logged every 5 s: the most watched addresses.
//!
//! Release builds keep the entry point and do nothing.

/// The title's image is mapped at `base`: sampling starts if asked for.
pub fn title_image_mapped(base: usize) {
    #[cfg(feature = "diagnostics")]
    on::start(base);
    #[cfg(not(feature = "diagnostics"))]
    let _ = base;
}

/// `"4fb0bd0-4fb0c30"` as offsets.
#[cfg(any(test, feature = "diagnostics"))]
fn range(spec: &str) -> Option<(usize, usize)> {
    let (a, b) = spec.trim().split_once('-')?;
    let parse = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let (a, b) = (parse(a)?, parse(b)?);
    (a < b).then_some((a, b))
}

#[cfg(test)]
mod tests {
    #[test]
    fn spin_sample_range() {
        assert_eq!(super::range("4fb0bd0-4fb0c30"), Some((0x4fb0bd0, 0x4fb0c30)));
        assert_eq!(super::range("0x10-0x20"), Some((0x10, 0x20)));
        assert_eq!(super::range("20-10"), None);
        assert_eq!(super::range("x"), None);
        super::title_image_mapped(0);
    }
}

#[cfg(feature = "diagnostics")]
mod on {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, GetThreadContext};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT,
        THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
    };

    /// `CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER`.
    const CONTEXT_CONTROL_INTEGER: u32 = 0x0010_0000 | 0x1 | 0x2;

    #[repr(C, align(16))]
    struct Aligned(CONTEXT);

    /// A watched address: samples, the last value waited for, the last value found there.
    #[derive(Default, Clone, Copy)]
    struct Seen {
        at: usize,
        samples: u64,
        target: u64,
        there: u64,
        threads: u32,
    }

    pub(super) fn start(base: usize) {
        let Some(spec) = std::env::var("VICTORY_SPIN_SAMPLE").ok() else {
            return;
        };
        let Some((first, past)) = super::range(&spec) else {
            tracing::warn!(spec, "VICTORY_SPIN_SAMPLE: expected <first>-<past>, hexadecimal offsets in the title's image");
            return;
        };
        let (first, past) = (base + first, base + past);
        let _ = std::thread::Builder::new().name("victory-spin-sample".into()).spawn(move || run(first, past));
        tracing::info!(first = format_args!("{first:#x}"), past = format_args!("{past:#x}"), "VICTORY_SPIN_SAMPLE: the title's waiting loop sampled");
    }

    /// The registers of thread `tid` (`rip`, `rdi`, `rsi`), read while it is stopped.
    fn regs(thread: HANDLE) -> Option<(usize, u64, u64)> {
        let mut ctx: Aligned = unsafe { std::mem::zeroed() };
        ctx.0.ContextFlags = CONTEXT_CONTROL_INTEGER;
        // SAFETY: a thread of this process, opened for this; it is let go again at once, and
        // nothing is allocated or locked meanwhile.
        unsafe {
            if SuspendThread(thread) == u32::MAX {
                return None;
            }
            let ok = GetThreadContext(thread, &mut ctx.0) != 0;
            ResumeThread(thread);
            ok.then(|| (ctx.0.Rip as usize, ctx.0.Rdi, ctx.0.Rsi))
        }
    }

    fn threads() -> Vec<u32> {
        let mut out = Vec::new();
        // SAFETY: a snapshot of the system's threads, walked and closed.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snap.is_null() || snap as isize == -1 {
                return out;
            }
            let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
            let mut e: THREADENTRY32 = std::mem::zeroed();
            e.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
            let mut more = Thread32First(snap, &mut e) != 0;
            while more {
                if e.th32OwnerProcessID == pid && e.th32ThreadID != me {
                    out.push(e.th32ThreadID);
                }
                more = Thread32Next(snap, &mut e) != 0;
            }
            CloseHandle(snap);
        }
        out
    }

    fn open(tid: u32) -> Option<HANDLE> {
        // SAFETY: a thread id of this process.
        let h = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid) };
        (!h.is_null()).then_some(h)
    }

    fn run(first: usize, past: usize) {
        let mut seen: Vec<Seen> = Vec::with_capacity(64);
        let mut watched: Vec<(u32, HANDLE)> = Vec::new();
        let (mut looks, mut inside) = (0u64, 0u64);
        let mut last_scan = std::time::Instant::now() - std::time::Duration::from_secs(2);
        let mut last_line = std::time::Instant::now();
        let note = |seen: &mut Vec<Seen>, rdi: u64, rsi: u64, tid_new: bool| {
            let at = rdi as usize;
            let mut there = [0u8; 8];
            let value = if crate::host::read_into(at as *const u8, &mut there) { u64::from_le_bytes(there) } else { u64::MAX };
            match seen.iter().position(|s| s.at == at) {
                Some(i) => {
                    let s = &mut seen[i];
                    s.samples += 1;
                    s.target = rsi;
                    s.there = value;
                    s.threads += u32::from(tid_new);
                }
                None if seen.len() < 64 => seen.push(Seen { at, samples: 1, target: rsi, there: value, threads: 1 }),
                None => {}
            }
        };
        loop {
            std::thread::sleep(std::time::Duration::from_millis(20));
            if last_scan.elapsed().as_secs() >= 1 {
                last_scan = std::time::Instant::now();
                for tid in threads() {
                    if watched.iter().any(|w| w.0 == tid) {
                        continue;
                    }
                    let Some(h) = open(tid) else { continue };
                    match regs(h) {
                        Some((rip, rdi, rsi)) if (first..past).contains(&rip) => {
                            note(&mut seen, rdi, rsi, true);
                            watched.push((tid, h));
                        }
                        _ => unsafe {
                            CloseHandle(h);
                        },
                    }
                }
            }
            for &(_, h) in &watched {
                looks += 1;
                if let Some((rip, rdi, rsi)) = regs(h) {
                    if (first..past).contains(&rip) {
                        inside += 1;
                        note(&mut seen, rdi, rsi, false);
                    }
                }
            }
            if last_line.elapsed().as_secs() >= 5 {
                last_line = std::time::Instant::now();
                seen.sort_unstable_by_key(|s| std::cmp::Reverse(s.samples));
                let line: Vec<String> = seen
                    .iter()
                    .take(8)
                    .map(|s| {
                        format!(
                            "{:#x} [{}] {} samples, waits for {:#x}, holds {:#x}",
                            s.at,
                            crate::census::CLASSES.get(crate::census::class_of(s.at)).copied().unwrap_or("?"),
                            s.samples,
                            s.target,
                            s.there
                        )
                    })
                    .collect();
                tracing::info!(
                    "title waiting loop (VICTORY_SPIN_SAMPLE): {} threads found in it; {inside} of {looks} looks at them inside it; watched: {}",
                    watched.len(),
                    line.join("; ")
                );
                seen.clear();
                (looks, inside) = (0, 0);
            }
        }
    }
}
