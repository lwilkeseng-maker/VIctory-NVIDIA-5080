//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
    /// The title waits for this fence: it took the value's address (its main
    /// thread watches that word with `monitorx`/`mwaitx`, run 85) or asked
    /// for an event or a blocking wait on it ([`watched`]).
    watched: AtomicBool,
}

/// Live fences by the address of their value, which titles also write
/// through a list's bottom-of-pipe writes ([`written`]).
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

impl Drop for Fence {
    fn drop(&mut self) {
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&((&raw const self.value) as usize));
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        watched: AtomicBool::new(false),
    });
    LIVE.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((&raw const fence.value) as usize, &raw const *fence as usize);
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    #[cfg(not(windows))]
    let _ = event;
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}

/// A queued wait or signal can outlive the title's last reference to its
/// fence: this keeps the fence until the command has run or its queue has
/// thrown it away. (The queues held fence addresses, and a fence the title
/// released was read after it was freed.)
#[cfg(windows)]
pub(crate) struct FenceRef(usize);

#[cfg(windows)]
impl FenceRef {
    /// A reference to `this`, which the caller holds one to.
    pub(crate) fn retain(this: This) -> Self {
        object::add_ref(this);
        Self(this as usize)
    }

    pub(crate) fn as_this(&self) -> This {
        self.0 as This
    }

    /// Holds no fence: a place taker for a job being rebuilt, never asked.
    pub(crate) const fn none() -> Self {
        Self(0)
    }
}

/// Another reference to the same fence.
#[cfg(windows)]
impl Clone for FenceRef {
    fn clone(&self) -> Self {
        if self.0 == 0 { Self(0) } else { Self::retain(self.as_this()) }
    }
}

#[cfg(windows)]
impl Drop for FenceRef {
    fn drop(&mut self) {
        if self.0 != 0 {
            release(self.as_this());
        }
    }
}
pub(crate) extern "system" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "system" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
/// Whether the title waits for `this` ([`Fence::watched`]): its signals are
/// what the title's frame stands on (`crate::queue`'s line,
/// `VICTORY_SIGNAL_SOON`, `VICTORY_SIGNAL_FIRST`).
pub(crate) fn watched(this: This) -> bool {
    !this.is_null() && fence(this).watched.load(Ordering::Relaxed)
}

fn watch(this: This) {
    let watched = &fence(this).watched;
    if !watched.load(Ordering::Relaxed) {
        watched.store(true, Ordering::Relaxed);
    }
}

extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    watch(this);
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        drop(waiters);
        return block_until(this, value);
    }
    waiters.push((value, event as usize));
    S_OK
}

/// What a blocking wait failed with before it blocked, and still fails with
/// when `VICTORY_FENCE_WAIT_MS` limits it and the limit passes.
const WAIT_FAILED: HRESULT = E_NOTIMPL;

/// `SetEventOnCompletion` without an event: the caller's thread blocks until
/// the fence reaches `value`, as D3D12 has it (no timeout).
///
/// What can move the fence meanwhile: another thread's signal, a queue's
/// held work once its own waits are met ([`crate::queue::release_held`]),
/// and, with submissions sent to the card and not waited for
/// (`crate::host::late`), their settling. If none of that gets it there
/// within [`FORCE_AFTER`], what queues still hold is run the way a present
/// runs it ([`crate::queue::force_held`]), and the wait goes on.
///
/// `VICTORY_FENCE_WAIT_MS=n` gives up after `n` ms with [`WAIT_FAILED`]
/// (for finding a wait nothing meets; unset, it waits as long as it takes).
#[cfg(windows)]
fn block_until(this: This, value: u64) -> HRESULT {
    use std::time::{Duration, Instant};
    const FORCE_AFTER: Duration = Duration::from_millis(250);
    static LIMIT: std::sync::OnceLock<Option<Duration>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_FENCE_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .map(Duration::from_millis)
    });
    let fence = fence(this);
    let reached = || fence.value.load(Ordering::Acquire) >= value;
    let settle = || {
        if crate::host::late() {
            crate::host::settle_for_fence();
        }
    };
    // What the title gave its queues before goes to the card first.
    crate::queue::before_sync();
    settle();
    crate::queue::release_held(false);
    let start = Instant::now();
    let mut forced = false;
    let mut told = Duration::ZERO;
    loop {
        let current = fence.value.load(Ordering::Acquire);
        if current >= value {
            return S_OK;
        }
        let waited = start.elapsed();
        if let Some(limit) = limit
            && waited >= limit
        {
            tracing::warn!(value, current, ?waited, "blocking fence wait gave up (VICTORY_FENCE_WAIT_MS)");
            return WAIT_FAILED;
        }
        if !forced && waited >= FORCE_AFTER {
            forced = true;
            tracing::warn!(
                value,
                current,
                "blocking fence wait not met: what queues hold runs now, as at a present"
            );
            crate::queue::force_held();
            settle();
            continue;
        }
        if waited >= told + Duration::from_secs(5) {
            told = waited;
            tracing::warn!(value, current, ?waited, "a blocking fence wait is still waiting");
        }
        // SAFETY: waits on the fence's value until a signal wakes it
        // (`WakeByAddressAll` in `set`) or 10 ms pass.
        unsafe {
            windows_sys::Win32::System::Threading::WaitOnAddress(
                (&raw const fence.value).cast(),
                (&raw const current).cast(),
                size_of::<u64>(),
                10,
            );
        }
        if !reached() {
            settle();
            crate::queue::release_held(false);
        }
    }
}

/// Without a host nothing but another thread's signal moves a fence; the
/// wait is refused rather than blocking for good.
#[cfg(not(windows))]
fn block_until(_: This, value: u64) -> HRESULT {
    tracing::warn!(value, "blocking fence wait without a host");
    WAIT_FAILED
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    #[cfg(feature = "diagnostics")]
    latency::reached(this as usize, value);
    #[cfg(windows)]
    if chain::on() {
        chain::reached(this as usize, value);
    }
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    fence.value.store(value, Ordering::Release);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
    drop(waiters);
    #[cfg(windows)]
    // SAFETY: wake any guest thread polling/blocking via WaitOnAddress on the fence's GPU VA.
    unsafe {
        windows_sys::Win32::System::Threading::WakeByAddressAll((&raw const fence.value).cast());
    }
}
/// A queue of the title's was asked to signal `fence` with `value` (diagnostics: the time until
/// the fence gets there is measured, [`latency`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn asked(fence: This, value: u64) {
    latency::asked(fence as usize, value);
}

/// How long the title's queue signals take to reach their fences: from the queue's `Signal` to
/// [`set`], logged every 5 s with the memory census. The title's main thread waits for such a
/// fence in a loop of its own (run 85: one fence, a value or a few ahead of it).
///
/// After the submission line (run 87: 15-19 ms of the 75-80, median) a signal that went behind
/// flights in the air (`crate::host::late_signal`) is split by stage: until the card had run the
/// flight it went behind (a thread of its own waits on the host's fence for it, [`behind`]), until
/// the relay took it with the flights ahead of it to land them ([`landing`]), until that landing's
/// fetch from the card's memory had come down ([`fetched`]), until what the flights' shaders wrote
/// was merged into title memory ([`merged`]), and until the fence was set (read-backs, bottom-of-pipe
/// writes and the signals ahead of it). A stage not seen takes no time: its part goes to the next.
#[cfg(feature = "diagnostics")]
pub(crate) mod latency {
    use std::sync::{Condvar, Mutex, MutexGuard};
    use std::time::Instant;

    /// A signal asked for, and when it got past each stage.
    struct Asked {
        fence: usize,
        value: u64,
        at: Instant,
        /// It left the submission line (`queue::behind`): what it is behind has been prepared and
        /// sent to the card.
        left: Option<Instant>,
        /// It went behind flights in the air: the value of the host's fence behind the last of them
        /// (`None`: behind flights being landed, which the card has run).
        behind: Option<Option<u64>>,
        /// The card had run that flight.
        card: Option<Instant>,
        /// The relay took it, with the flights ahead of it, to land them.
        landing: Option<Instant>,
        /// That landing's fetch from the card's memory had come down (none: nothing was fetched).
        fetched: Option<Instant>,
        /// What the landing's flights' shaders wrote was in title memory.
        merged: Option<Instant>,
    }

    /// A signal reached: microseconds in all and from leaving the line (`u32::MAX`: not seen
    /// leaving it); after the line, by stage, if it went behind flights; whether its landing
    /// fetched; whether the relay cut landings at signals then (`crate::land::sooner`).
    struct Took {
        all: u32,
        after: u32,
        stages: Option<[u32; STAGES]>,
        fetch: bool,
        sooner: bool,
    }

    /// The card, the relay taking it, the fetch, merging, the rest until the fence is set.
    const STAGES: usize = 5;

    struct State {
        asked: Vec<Asked>,
        took: Vec<Took>,
    }
    static STATE: Mutex<State> = Mutex::new(State { asked: Vec::new(), took: Vec::new() });
    /// Told when a signal goes behind a flight, for the thread that waits for the card.
    #[cfg(windows)]
    static BEHIND: Condvar = Condvar::new();
    /// When the relay's last fetch came down, for the landing under way ([`merged`] takes it).
    static FETCHED: Mutex<Option<Instant>> = Mutex::new(None);

    fn state() -> MutexGuard<'static, State> {
        STATE.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn asked(fence: usize, value: u64) {
        let mut s = state();
        if s.asked.len() < 4096 {
            s.asked.push(Asked {
                fence,
                value,
                at: Instant::now(),
                left: None,
                behind: None,
                card: None,
                landing: None,
                fetched: None,
                merged: None,
            });
        }
    }

    /// The signals `(fence, value)` asked for and not reached.
    fn each(s: &mut State, fence: usize, value: u64) -> impl Iterator<Item = &mut Asked> {
        s.asked.iter_mut().filter(move |a| a.fence == fence && a.value == value)
    }

    /// The signal left the submission line (`queue::behind`): what it is behind has been prepared
    /// and sent to the card.
    pub(crate) fn left_line(fence: usize, value: u64) {
        let now = Instant::now();
        for a in each(&mut state(), fence, value).filter(|a| a.left.is_none()) {
            a.left = Some(now);
        }
    }

    /// The signal went behind the flights in the air (`crate::host::late_signal`, under the line's
    /// lock): `flight` is the value `card` (the host's fence) is given behind the last of them,
    /// `None` if they are being landed (the card has run them).
    #[cfg(windows)]
    pub(crate) fn behind(fence: usize, value: u64, flight: Option<u64>, card: &windows::Win32::Graphics::Direct3D12::ID3D12Fence) {
        static WATCH: std::sync::Once = std::sync::Once::new();
        WATCH.call_once(|| {
            struct Card(windows::Win32::Graphics::Direct3D12::ID3D12Fence);
            // SAFETY: D3D12 fences are free-threaded.
            unsafe impl Send for Card {}
            let card = Card(card.clone());
            if let Err(e) = std::thread::Builder::new().name("victory-signal-card".into()).spawn(move || watch(&card.0)) {
                tracing::warn!(error = %e, "no thread to see when the card has run what a signal is behind");
            }
        });
        let now = Instant::now();
        for a in each(&mut state(), fence, value).filter(|a| a.behind.is_none()) {
            a.behind = Some(flight);
            if flight.is_none() {
                a.card = Some(now);
            }
        }
        if flight.is_some() {
            BEHIND.notify_one();
        }
    }

    /// The thread that notes when the card has run the flights signals went behind: it waits on
    /// the host's fence for the first of them.
    #[cfg(windows)]
    fn watch(card: &windows::Win32::Graphics::Direct3D12::ID3D12Fence) {
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        // SAFETY: a plain event of our own.
        let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
            tracing::warn!("no event to see when the card has run what a signal is behind");
            return;
        };
        loop {
            let first = {
                let mut s = state();
                loop {
                    let first = s.asked.iter().filter(|a| a.card.is_none()).filter_map(|a| a.behind.flatten()).min();
                    if let Some(first) = first {
                        break first;
                    }
                    s = BEHIND.wait(s).unwrap_or_else(|e| e.into_inner());
                }
            };
            // SAFETY: the host's fence and this thread's event.
            if unsafe { card.SetEventOnCompletion(first, event) }.is_ok() {
                // (A signal reached meanwhile is left out: at most 100 ms on it.)
                // SAFETY: as above.
                unsafe { WaitForSingleObject(event, 100) };
            } else {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            // SAFETY: a plain query.
            let done = unsafe { card.GetCompletedValue() };
            let now = Instant::now();
            for a in state().asked.iter_mut().filter(|a| a.card.is_none() && a.behind.flatten().is_some_and(|f| f <= done)) {
                a.card = Some(now);
            }
        }
    }

    /// The relay took `signals` (fence, value), with the flights ahead of them, to land them.
    pub(crate) fn landing(signals: &[(usize, u64)]) {
        mark(signals, |a, now| a.landing = Some(now));
    }

    /// The relay's fetch from the card's memory came down.
    pub(crate) fn fetched() {
        *FETCHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }

    /// What the flights ahead of `signals` wrote is in title memory (fetched, if anything was).
    pub(crate) fn merged(signals: &[(usize, u64)]) {
        let fetched = FETCHED.lock().unwrap_or_else(|e| e.into_inner()).take();
        mark(signals, |a, now| {
            a.fetched = fetched;
            a.merged = Some(now);
        });
    }

    fn mark(signals: &[(usize, u64)], put: impl Fn(&mut Asked, Instant)) {
        if signals.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut s = state();
        for &(fence, value) in signals {
            for a in each(&mut s, fence, value) {
                put(a, now);
            }
        }
    }

    pub(super) fn reached(fence: usize, value: u64) {
        let now = Instant::now();
        #[cfg(windows)]
        let sooner = crate::land::sooner();
        #[cfg(not(windows))]
        let sooner = false;
        let mut s = state();
        let State { asked, took } = &mut *s;
        let us = |from: Instant, to: Instant| to.saturating_duration_since(from).as_micros().min(u128::from(u32::MAX - 1)) as u32;
        asked.retain(|a| {
            if a.fence != fence || a.value > value {
                return true;
            }
            if took.len() < 65536 {
                // Each stage from where the one before it ended, never past the set.
                let stages = a.behind.map(|_| {
                    let left = a.left.unwrap_or(a.at).min(now);
                    // (Not seen by the thread that waits for the card: when the relay took it,
                    // which it does only once the card has run it.)
                    let card = a.card.or(a.landing).unwrap_or(now).clamp(left, now);
                    let card = a.landing.map_or(card, |l| card.min(l.max(left)));
                    let landing = a.landing.unwrap_or(card).clamp(card, now);
                    let fetched = a.fetched.unwrap_or(landing).clamp(landing, now);
                    let merged = a.merged.unwrap_or(fetched).clamp(fetched, now);
                    [us(left, card), us(card, landing), us(landing, fetched), us(fetched, merged), us(merged, now)]
                });
                took.push(Took {
                    all: us(a.at, now),
                    after: a.left.map_or(u32::MAX, |left| us(left, now)),
                    stages,
                    fetch: a.fetched.is_some(),
                    sooner,
                });
            }
            false
        });
    }

    fn summary(mut v: Vec<u32>) -> String {
        if v.is_empty() {
            return "none".into();
        }
        v.sort_unstable();
        let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize] as f64 / 1000.0;
        let mean = v.iter().map(|&t| f64::from(t)).sum::<f64>() / v.len() as f64 / 1000.0;
        format!("mean {mean:.2} ms, median {:.2}, p90 {:.2}, longest {:.2}", at(0.5), at(0.9), at(1.0))
    }

    /// The line over the last `frames` frames.
    pub(crate) fn line(frames: f64) {
        let took = std::mem::take(&mut state().took);
        if took.is_empty() {
            return;
        }
        let n = took.len();
        let all: Vec<u32> = took.iter().map(|t| t.all).collect();
        let line_part: Vec<u32> = took.iter().filter(|t| t.after != u32::MAX).map(|t| t.all - t.after.min(t.all)).collect();
        let after: Vec<u32> = took.iter().filter(|t| t.after != u32::MAX).map(|t| t.after).collect();
        let seen = after.len();
        tracing::info!(
            "the title's queue signals to their fences: {:.1} a frame; in all {}; of the {seen} seen leaving the submission line, in the line {}, after it (the card, landing) {}",
            n as f64 / frames,
            summary(all),
            summary(line_part),
            summary(after)
        );
        let cut = cuts(frames);
        // After the line, by stage; with the relay's landings cut at signals and not, apart (a
        // run that changes `VICTORY_LAND_SOONER` while the title runs, `crate::ab`).
        for sooner in [false, true] {
            let these: Vec<&Took> = took.iter().filter(|t| t.sooner == sooner).collect();
            let staged: Vec<[u32; STAGES]> = these.iter().filter_map(|t| t.stages).collect();
            if staged.is_empty() {
                continue;
            }
            let at_once = these.iter().filter(|t| t.stages.is_none() && t.after != u32::MAX).count();
            let fetched = these.iter().filter(|t| t.stages.is_some() && t.fetch).count();
            let stage = |i: usize| summary(staged.iter().map(|s| s[i]).collect());
            tracing::info!(
                "the title's queue signals after the submission line, by stage (VICTORY_LAND_SOONER={}): {} went behind flights in the \
                 air, {at_once} were set at once; until the card had run the flight ahead {}; then until the relay took them to land {}; \
                 its fetch from the card's memory {} ({fetched} in a landing that fetched); merging {}; until the fence was set (read-backs, \
                 bottom-of-pipe writes, the signals ahead) {}; the relay's landings cut at a signal {:.1} a frame",
                u8::from(sooner),
                staged.len(),
                stage(0),
                stage(1),
                stage(2),
                stage(3),
                stage(4),
                cut,
            );
        }
    }

    /// Landings the relay cut at a signal since the last line, per frame (once for both lines).
    fn cuts(frames: f64) -> f64 {
        #[cfg(windows)]
        {
            crate::land::cuts() as f64 / frames
        }
        #[cfg(not(windows))]
        {
            let _ = frames;
            0.0
        }
    }
}

/// The chain from the title's queue `Signal` to its fence being set, in every build (the diagnostics
/// line [`latency`] has it by finer stage): a line with the frame-rate line, on unless
/// `VICTORY_CHAIN_LINE=0`.
///
/// Why: the title's main thread waits in its own loop for a fence's value in memory (runs 84-85),
/// a counter its queues signal some 13 times a frame and that it waits for at 1 to 6 ahead of what
/// it holds. On the console that value comes a little after the card ran the work; here the signal
/// first stands in our line (`queue::behind`) behind what its queue and the others were given
/// before it, until the thread that serves the line has prepared and sent all of that, then behind
/// the flights in the air on the card, then the relay lands the flight before it and sets the
/// fence. Run 138: frames of 53 ms while the card's lists take 41-44 ms and the submitting thread
/// 35-43 ms: longer than both, so the frame is that chain's length, not either's throughput.
///
/// Per signal: the time in the line, with what stood in it ahead of the signal when it was asked
/// (submissions of its own queue, of other queues); the time behind flights on the card until the
/// relay took it to land (with the host lists in the air when it went behind them); the landing
/// until the fence was set. Signals of fences the title waits for ([`watched`]) apart.
#[cfg(windows)]
pub(crate) mod chain {
    use std::sync::{Mutex, MutexGuard};
    use std::time::{Duration, Instant};

    use crate::object::This;

    /// Whether the chain is measured (`VICTORY_CHAIN_LINE`, on unless `0`).
    pub(crate) fn on() -> bool {
        crate::toggled!("VICTORY_CHAIN_LINE")
    }

    struct Asked {
        fence: usize,
        value: u64,
        at: Instant,
        watched: bool,
        /// Submissions in our line ahead of it when it was asked: of its queue, of other queues.
        own: u16,
        other: u16,
        /// It left our line (what it is behind was prepared and sent).
        left: Option<Instant>,
        /// It went behind flights in the air, with this many host lists in the air.
        lists: Option<u32>,
        /// The relay took it, with the flights ahead of it, to land them.
        landing: Option<Instant>,
    }

    /// A signal reached: microseconds in all, in the line, behind flights on the card, landing.
    struct Took {
        watched: bool,
        us: [u32; 4],
        own: u16,
        other: u16,
        lists: Option<u32>,
    }

    struct State {
        asked: Vec<Asked>,
        took: Vec<Took>,
    }
    static STATE: Mutex<State> = Mutex::new(State { asked: Vec::new(), took: Vec::new() });

    /// (Takes no other lock while it is held.)
    fn state() -> MutexGuard<'static, State> {
        STATE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A queue of the title's was asked to signal `fence` with `value`, with `own` submissions of
    /// its queue and `other` of other queues ahead of it in our line.
    pub(crate) fn asked(fence: This, value: u64, own: usize, other: usize) {
        let watched = super::watched(fence);
        let now = Instant::now();
        let mut s = state();
        if s.asked.len() < 4096 {
            s.asked.push(Asked {
                fence: fence as usize,
                value,
                at: now,
                watched,
                own: own.min(u16::MAX as usize) as u16,
                other: other.min(u16::MAX as usize) as u16,
                left: None,
                lists: None,
                landing: None,
            });
        }
    }

    fn each(s: &mut State, fence: usize, value: u64) -> impl Iterator<Item = &mut Asked> {
        s.asked.iter_mut().filter(move |a| a.fence == fence && a.value == value)
    }

    /// The signal left our line: what it is behind was prepared and sent to the card.
    pub(crate) fn left_line(fence: This, value: u64) {
        let now = Instant::now();
        for a in each(&mut state(), fence as usize, value).filter(|a| a.left.is_none()) {
            a.left = Some(now);
        }
    }

    /// The signal went behind the flights in the air, `lists` host lists of them
    /// (`crate::host::late_signal`).
    pub(crate) fn behind_flights(fence: This, value: u64, lists: usize) {
        let now = Instant::now();
        for a in each(&mut state(), fence as usize, value).filter(|a| a.lists.is_none()) {
            a.lists = Some(lists.min(u32::MAX as usize) as u32);
            // (Not seen leaving the line: it left it now.)
            a.left.get_or_insert(now);
        }
    }

    /// The relay took `signals` (fence, value), with the flights ahead of them, to land them.
    pub(crate) fn landing(signals: &[(usize, u64)]) {
        if signals.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut s = state();
        for &(fence, value) in signals {
            for a in each(&mut s, fence, value) {
                a.landing.get_or_insert(now);
            }
        }
    }

    /// `fence` was set to `value`.
    pub(super) fn reached(fence: usize, value: u64) {
        let now = Instant::now();
        let mut s = state();
        let State { asked, took } = &mut *s;
        asked.retain(|a| {
            if a.fence != fence || a.value > value {
                return true;
            }
            if took.len() < 65536 {
                took.push(Took { watched: a.watched, us: split(a, now), own: a.own, other: a.other, lists: a.lists });
            }
            false
        });
    }

    /// Microseconds from the call to `now`: in all, in the line, behind flights on the card,
    /// landing (a stage not seen takes no time; its part goes to the next).
    fn split(a: &Asked, now: Instant) -> [u32; 4] {
        let us = |from: Instant, to: Instant| to.saturating_duration_since(from).as_micros().min(u128::from(u32::MAX - 1)) as u32;
        let left = a.left.unwrap_or(a.at).clamp(a.at, now);
        let landing = match a.lists {
            Some(_) => a.landing.unwrap_or(now).clamp(left, now),
            None => left,
        };
        [us(a.at, now), us(a.at, left), us(left, landing), us(landing, now)]
    }

    fn summary(mut v: Vec<u32>) -> String {
        if v.is_empty() {
            return "none".into();
        }
        v.sort_unstable();
        let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize] as f64 / 1000.0;
        let mean = v.iter().map(|&t| f64::from(t)).sum::<f64>() / v.len() as f64 / 1000.0;
        format!("mean {mean:.1} ms, median {:.1}, p90 {:.1}", at(0.5), at(0.9))
    }

    /// The line over the last `frames` frames; `switches` says what was on.
    pub(crate) fn line(frames: f64, switches: &str) {
        let took = {
            let mut s = state();
            // Asked and never reached (a fence released, a value never signalled): let go.
            let old = Duration::from_secs(10);
            s.asked.retain(|a| a.at.elapsed() < old);
            std::mem::take(&mut s.took)
        };
        if took.is_empty() || frames <= 0.0 {
            return;
        }
        let part = |watched: bool| {
            let these: Vec<&Took> = took.iter().filter(|t| t.watched == watched).collect();
            let n = these.len().max(1) as f64;
            let stage = |i: usize| summary(these.iter().map(|t| t.us[i]).collect());
            let behind: Vec<&&Took> = these.iter().filter(|t| t.lists.is_some()).collect();
            format!(
                "{:.1} a frame, from the Signal call to the fence set {}; in our line {} (when asked {:.1} submissions of its \
                 queue and {:.1} of other queues ahead in it); behind flights on the card {} ({:.0} % went behind flights, \
                 {:.0} host lists in the air then); landing {}",
                these.len() as f64 / frames,
                stage(0),
                stage(1),
                these.iter().map(|t| f64::from(t.own)).sum::<f64>() / n,
                these.iter().map(|t| f64::from(t.other)).sum::<f64>() / n,
                stage(2),
                behind.len() as f64 * 100.0 / n,
                behind.iter().filter_map(|t| t.lists).map(f64::from).sum::<f64>() / behind.len().max(1) as f64,
                stage(3),
            )
        };
        tracing::info!(
            "the title's waits per frame ({switches}): signals of fences it waits for (their value's address or an event \
             asked): {}; signals of other fences: {}",
            part(true),
            part(false)
        );
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Each stage from where the one before ended; a stage not seen takes no time.
        #[test]
        fn a_signal_is_split_by_stage() {
            let at = Instant::now();
            let ms = |n: u64| at + Duration::from_millis(n);
            let mut a = Asked {
                fence: 1,
                value: 1,
                at,
                watched: true,
                own: 0,
                other: 0,
                left: Some(ms(30)),
                lists: Some(100),
                landing: Some(ms(45)),
            };
            assert_eq!(split(&a, ms(47)), [47_000, 30_000, 15_000, 2_000]);
            // Set when it left the line (nothing in the air).
            a.lists = None;
            assert_eq!(split(&a, ms(31)), [31_000, 30_000, 0, 1_000]);
            // Never seen leaving: all of it after the call.
            a.left = None;
            assert_eq!(split(&a, ms(5)), [5_000, 0, 0, 5_000]);
        }
    }
}

/// A list's bottom-of-pipe write of `bytes` at `at` has landed
/// (`crate::queue::Written::write`). If it went into a fence's value (the
/// console hands out its address), the events waiting for what the fence
/// holds now are set, as a signal sets them.
pub(crate) fn written(at: usize, bytes: usize) {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((&start, &fence)) = live.range(..at + bytes).next_back() else {
        return;
    };
    if start + size_of::<u64>() <= at {
        return;
    }
    // SAFETY: a live fence: one being dropped is taken off the list first,
    // under the lock held here.
    let fence = unsafe { &*(fence as *const Fence) };
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    let value = fence.value.load(Ordering::Acquire);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    #[cfg(windows)]
    crate::queue::release_held(false);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    // The title reads (and may wait on) the value there.
    watch(this);
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::FENCE);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "system" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        // The title reads the value at the fence's address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // Without an event the wait blocks until another thread's signal.
        assert_eq!(wait(f, 5, std::ptr::null_mut()), S_OK, "already reached");
        let shared = f as usize;
        let signaller = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            signal(shared as This, 9)
        });
        let started = std::time::Instant::now();
        assert_eq!(wait(f, 9, std::ptr::null_mut()), S_OK);
        assert!(started.elapsed() >= std::time::Duration::from_millis(40));
        assert_eq!(signaller.join().unwrap(), S_OK);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(f, 0x40)(f), 9);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A null event blocks until the value is reached, however long that
    /// takes, by a signal from another thread or by a write at the fence's
    /// address; it neither fails nor gives up.
    #[test]
    fn a_null_event_blocks_until_the_value_is_reached() {
        type Wait = extern "system" fn(This, u64, *mut c_void) -> HRESULT;
        type Signal = extern "system" fn(This, u64) -> HRESULT;
        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let wait = slot::<Wait>(f, 0x48);
        let address = f as usize;
        let late = std::time::Duration::from_millis(400);

        let signaller = std::thread::spawn(move || {
            std::thread::sleep(late);
            let f = address as This;
            slot::<Signal>(f, 0x50)(f, 3)
        });
        let start = std::time::Instant::now();
        assert_eq!(wait(f, 3, std::ptr::null_mut()), S_OK);
        assert!(start.elapsed() >= late, "returned before the signal");
        assert_eq!(completed(f), 3);
        assert_eq!(signaller.join().unwrap(), S_OK);

        // A list's bottom-of-pipe write at the fence's GPU address.
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f) as usize;
        let writer = std::thread::spawn(move || {
            std::thread::sleep(late);
            crate::queue::Written::Value(7).write(at as *mut u8, 8);
        });
        let start = std::time::Instant::now();
        assert_eq!(wait(f, 7, std::ptr::null_mut()), S_OK);
        assert!(start.elapsed() >= late, "returned before the write");
        assert_eq!(completed(f), 7);
        writer.join().unwrap();
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// A fence is watched once the title takes its value's address or asks
    /// for an event on it; not before.
    #[test]
    fn a_fence_is_watched_once_its_address_or_an_event_is_asked() {
        let [mut f, mut g] = [std::ptr::null(); 2];
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut g), S_OK);
        assert!(!watched(f) && !watched(g) && !watched(std::ptr::null()));
        slot::<extern "system" fn(This) -> u64>(f, 0x60)(f);
        assert!(watched(f) && !watched(g));
        // Already reached: the event (none here) is not waited for, but the
        // fence is watched all the same.
        assert_eq!(slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(g, 0x48)(g, 0, std::ptr::null_mut()), S_OK);
        assert!(watched(g));
        for fence in [f, g] {
            assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
        }
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "system" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "system" fn(This) -> u32;
        type Release = extern "system" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }

    /// A list's bottom-of-pipe write at the fence's GPU address sets the
    /// events waiting for the value it writes, as a signal does.
    #[cfg(windows)]
    #[test]
    fn a_write_at_the_fence_address_sets_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, 0, &FENCE_IIDS[0], &mut f), S_OK);
        let wait = slot::<extern "system" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let at = slot::<extern "system" fn(This) -> u64>(f, 0x60)(f) as *mut u8;
        // SAFETY: plain auto-reset events.
        let events = [(); 2].map(|()| unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) });
        assert!(events.iter().all(|e| !e.is_null()));
        assert_eq!(wait(f, 5, events[0]), S_OK);
        assert_eq!(wait(f, 9, events[1]), S_OK);
        // SAFETY (below): valid events.
        let set = |e| unsafe { WaitForSingleObject(e, 0) } == WAIT_OBJECT_0;

        crate::queue::Written::Value(5).write(at, 8);
        assert_eq!(completed(f), 5);
        assert!(set(events[0]), "the event for 5 is set");
        assert!(!set(events[1]), "the event for 9 is not");
        // Four bytes, the low half of the value.
        crate::queue::Written::Value(9).write(at, 4);
        assert_eq!(completed(f), 9);
        assert!(set(events[1]), "the event for 9 is set");

        for e in events {
            // SAFETY: ours.
            unsafe { CloseHandle(e) };
        }
        assert_eq!(slot::<extern "system" fn(This) -> u32>(f, 0x10)(f), 0);
    }
}
