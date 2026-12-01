//! Host pipelines alike in all they hold (`VICTORY_PIPELINE_SHARE=1`, off by
//! default): a pipeline set for a title command whose host description is
//! that of the pipeline bound already is not set again.
//!
//! Why: on the RTX 5080 the card pays per command, not per pixel (runs
//! 108-109: ~9,400-12,000 title commands a frame, DLSS Performance no
//! faster), and another pipeline is the dearest thing set between two
//! commands (`crate::draw::overhead`: 0.7-2.9 us, against 0.02 for another
//! pair of heaps and ~0.004 a root constant set). Outdoors the title's
//! commands set ~4,600 pipelines a frame (run 128), nearly every one another
//! object than the one before (23 the same again). But a host pipeline is
//! made for each title pipeline that draws (and for each target layout it
//! draws to), and title pipelines that differ only in what the host does not
//! keep (console-only state, the same shaders in another container) come out
//! the same: the same library name (`library::name`, the hash of the root
//! signature, the translated code and the whole graphics state), loaded
//! again as another object. The driver cannot know two such objects are the
//! same and sets the second in full.
//!
//! So each host pipeline is given the number of its library name
//! ([`id`]: one number for every pipeline of the same name in the run), and
//! the binding ([`crate::draw`]) keeps the bound pipeline when the next has
//! the same number: the same description, so the same state on the card.
//! The pipeline kept stays alive while the list runs (it was kept when it
//! was set). Root signatures need nothing: they are part of the name, and
//! the host gives one object for one layout.
//!
//! The counters run with the switch off too: the frame line says how many
//! pipeline sets a frame were of a pipeline alike to the one bound (what the
//! switch leaves out), and how many host pipelines were alike to an earlier
//! one in all.
//!
//! In-run A/B (diagnostics or `ab` builds): `VICTORY_AB=<s>,VICTORY_PIPELINE_SHARE`.
//! Safe to flip at any command: both sides bind a pipeline of the same
//! description.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether a pipeline alike to the bound one is left out.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCE.get() {
        return on;
    }
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_PIPELINE_SHARE") {
        return on;
    }
    set()
}

#[cfg(test)]
thread_local! {
    /// Tests: the switch as this thread's test sets it.
    pub(crate) static FORCE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn set() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_SHARE").is_some_and(|v| v == "1"))
}

/// The library names seen, by their numbers (from 1).
static NAMES: Mutex<Option<HashMap<String, u32>>> = Mutex::new(None);

/// Host pipelines given a number, and of them those whose name had one
/// already.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The number of a host pipeline made under the library name `name`: the
/// same for every pipeline of that name in the run, never 0.
pub(crate) fn id(name: &str) -> u32 {
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let names = names.get_or_insert_with(HashMap::new);
    MADE[0].fetch_add(1, Relaxed);
    if let Some(&id) = names.get(name) {
        MADE[1].fetch_add(1, Relaxed);
        return id;
    }
    let id = names.len() as u32 + 1;
    names.insert(name.to_owned(), id);
    id
}

/// Whether a pipeline numbered `next` may be left out with the pipeline
/// numbered `bound` on the list (0: no number, never alike).
pub(crate) fn alike(bound: u32, next: u32) -> bool {
    bound != 0 && bound == next
}

/// Of the title's pipeline sets since the last line: those of a pipeline
/// alike to the bound one, and of them those left out.
static SETS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A pipeline alike to the bound one was asked for; `left` if it was not set.
pub(crate) fn count(left: bool) {
    SETS[0].fetch_add(1, Relaxed);
    if left {
        SETS[1].fetch_add(1, Relaxed);
    }
}

/// The frame line: per frame of the last `frames`.
pub(crate) fn line(frames: f64) {
    let [alike, left] = [0, 1].map(|i| SETS[i].swap(0, Relaxed) as f64 / frames);
    let [made, again] = [0, 1].map(|i| MADE[i].load(Relaxed));
    if made == 0 {
        return;
    }
    tracing::info!(
        "pipelines alike: {alike:.0} pipeline sets a frame were of a host pipeline alike in all to the one bound \
         (VICTORY_PIPELINE_SHARE=1 leaves them out: now {}), {left:.0} left out; of {made} host pipelines made, \
         {again} alike to an earlier one",
        if on() { "on" } else { "off" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_name_one_number_and_none_is_zero() {
        let a = id("share-test-a");
        let b = id("share-test-b");
        assert_ne!(a, 0);
        assert_ne!(b, 0);
        assert_ne!(a, b);
        assert_eq!(id("share-test-a"), a);
        assert!(alike(a, a));
        assert!(!alike(a, b));
        // Pipelines without a number (made outside the library's naming)
        // are never alike, nor is nothing bound.
        assert!(!alike(0, 0));
        assert!(!alike(0, a));
        assert!(!alike(a, 0));
    }
}
