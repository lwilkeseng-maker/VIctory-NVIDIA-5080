//! Byte buffers kept for reuse between the threads that need them, and let
//! go once nobody took them for a while.
//!
//! A buffer a thread keeps for itself (`thread_local!`) is as big as the
//! biggest thing that thread ever put in it, for the run: the heap line of
//! 2026-11-30 (indoors, seven minutes) had 159 MB in nine such buffers of
//! `crate::texture`'s reads (16 and 32 MiB each: a big texture's memory, read
//! once to see whether it changed), most of them of threads that never read
//! one so big again. A pool here holds as many buffers as threads needed at
//! once, hands the smallest that fits to whoever asks, and a thread of its
//! own (one for all pools, awake every five seconds) gives back to the
//! system those nobody took for [`idle_seconds`].
//!
//! What it costs: the pool's lock twice per use (taken for a look at a
//! handful of entries), so it is for big buffers, whose use dwarfs that;
//! nothing a frame otherwise.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// Counts the wakes of the thread that lets idle buffers go.
static TICK: AtomicU32 = AtomicU32::new(0);
const WAKE: std::time::Duration = std::time::Duration::from_secs(5);

/// The pools the thread looks at.
static POOLS: Mutex<Vec<&'static Pool>> = Mutex::new(Vec::new());

/// The seconds a buffer may lie idle (`VICTORY_IDLE_POOL_S`, 30 unless set;
/// `0`: for good).
pub(crate) fn idle_seconds() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_IDLE_POOL_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30u64).min(86_400))
}

/// A pool of byte buffers.
pub(crate) struct Pool {
    /// Each with the tick it was given back at.
    held: Mutex<Vec<(Vec<u8>, u32)>>,
    /// Buffers let go idle since the start, and their bytes.
    gone: [AtomicU64; 2],
    watched: std::sync::Once,
}

impl Pool {
    pub(crate) const fn new() -> Pool {
        Pool { held: Mutex::new(Vec::new()), gone: [const { AtomicU64::new(0) }; 2], watched: std::sync::Once::new() }
    }

    /// A buffer of at least `n` bytes (their contents are whatever its last
    /// user left, or zeros): the smallest kept that holds them and is not
    /// over four times as long, else a new one.
    pub(crate) fn take(&self, n: usize) -> Vec<u8> {
        let kept = {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            let fit = held
                .iter()
                .enumerate()
                .filter(|(_, (v, _))| v.len() >= n && v.len() / 4 <= n)
                .min_by_key(|(_, (v, _))| v.len())
                .map(|(i, _)| i);
            fit.map(|i| held.swap_remove(i).0)
        };
        kept.unwrap_or_else(|| vec![0; n])
    }

    /// Gives a buffer back for the next [`Pool::take`].
    pub(crate) fn give(&'static self, buffer: Vec<u8>) {
        self.watched.call_once(|| watch(self));
        self.held.lock().unwrap_or_else(|e| e.into_inner()).push((buffer, TICK.load(Relaxed)));
    }

    /// Lets go what was given back `idle` ticks before `now` or earlier.
    fn trim(&self, now: u32, idle: u32) {
        let gone: Vec<Vec<u8>> = {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            let mut gone = Vec::new();
            let mut i = 0;
            while i < held.len() {
                if now.wrapping_sub(held[i].1) >= idle {
                    gone.push(held.swap_remove(i).0);
                } else {
                    i += 1;
                }
            }
            gone
        };
        if !gone.is_empty() {
            self.gone[0].fetch_add(gone.len() as u64, Relaxed);
            self.gone[1].fetch_add(gone.iter().map(|v| v.capacity() as u64).sum(), Relaxed);
        }
        // (Freed here, outside the lock.)
    }

    /// For the RAM line: buffers kept and their bytes, buffers let go idle
    /// since the start and their bytes.
    pub(crate) fn ram(&self) -> [u64; 4] {
        let (kept, bytes) = {
            let held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            (held.len() as u64, held.iter().map(|(v, _)| v.capacity() as u64).sum::<u64>())
        };
        [kept, bytes, self.gone[0].load(Relaxed), self.gone[1].load(Relaxed)]
    }
}

/// Has the thread look at `pool` too, and starts it the first time.
fn watch(pool: &'static Pool) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let idle = idle_seconds();
    if idle == 0 {
        return;
    }
    POOLS.lock().unwrap_or_else(|e| e.into_inner()).push(pool);
    STARTED.call_once(|| {
        let idle = idle.div_ceil(WAKE.as_secs()).max(1) as u32;
        let _ = std::thread::Builder::new().name("victory-idle-pools".into()).spawn(move || {
            loop {
                std::thread::sleep(WAKE);
                let now = TICK.fetch_add(1, Relaxed).wrapping_add(1);
                let pools: Vec<&'static Pool> = POOLS.lock().unwrap_or_else(|e| e.into_inner()).clone();
                for pool in pools {
                    pool.trim(now, idle);
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest buffer that fits is handed out again; one far too big
    /// for the ask is left for a bigger one; idle ones go, with their count.
    #[test]
    fn a_buffer_given_back_is_taken_again_and_goes_when_idle() {
        let pool = Pool::new();
        let put = |n: usize, tick: u32| pool.held.lock().unwrap().push((vec![7u8; n], tick));
        put(1 << 20, 0);
        put(4 << 20, 0);
        put(64 << 20, 5);
        let got = pool.take(3 << 20);
        assert_eq!((got.len(), got[0]), (4 << 20, 7));
        // Nothing fits 8 MiB but the 64 MiB one, which is over four times
        // as long: a new one, of zeros.
        let new = pool.take(8 << 20);
        assert_eq!((new.len(), new[0]), (8 << 20, 0));
        assert_eq!(pool.ram()[..2], [2, 65 << 20]);
        pool.trim(6, 6);
        assert_eq!(pool.ram(), [1, 64 << 20, 1, 1 << 20]);
        pool.trim(11, 6);
        assert_eq!(pool.ram(), [0, 0, 2, 65 << 20]);
    }
}
