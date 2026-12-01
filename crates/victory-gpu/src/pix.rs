//! PIX on Windows GPU captures of the host's own frames (diagnostics).
//!
//! `VICTORY_PIX_FRAMES=<n>[,<n>...]`: PIX's capturer (`WinPixGpuCapturer.dll`, from
//! `VICTORY_PIX_DIR` or the newest `C:\Program Files\Microsoft PIX\<version>`) is loaded before
//! the host device is made, and the frames listed are captured to
//! `<VICTORY_CAPTURE or the temp folder>\pix-<n>.wpix` through its `CaptureNextFrame` export,
//! with no PIX window running. `pixtool open-capture` then lists every event and saves any
//! resource at any draw or dispatch.

use std::path::PathBuf;
use std::sync::OnceLock;

type CaptureNextFrame = unsafe extern "system" fn(*const u16, u32) -> i32;

fn frames() -> &'static [u64] {
    static FRAMES: OnceLock<Vec<u64>> = OnceLock::new();
    FRAMES.get_or_init(|| {
        std::env::var("VICTORY_PIX_FRAMES")
            .unwrap_or_default()
            .split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    })
}

fn dll() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VICTORY_PIX_DIR") {
        return Some(PathBuf::from(dir).join("WinPixGpuCapturer.dll"));
    }
    let root = PathBuf::from(r"C:\Program Files\Microsoft PIX");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&root).ok()?.flatten().map(|e| e.path()).collect();
    versions.sort();
    versions.into_iter().rev().map(|v| v.join("WinPixGpuCapturer.dll")).find(|p| p.exists())
}

static CAPTURE: OnceLock<Option<CaptureNextFrame>> = OnceLock::new();

/// Loads the capturer when frames are asked for; before the host device is made.
pub(crate) fn load() {
    CAPTURE.get_or_init(|| {
        if frames().is_empty() {
            return None;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let path = dll()?;
        let wide: Vec<u16> = path.as_os_str().encode_wide_nul();
        // SAFETY: a NUL-terminated path; the module stays loaded for the life of the process.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            tracing::warn!(dll = %path.display(), "PIX capturer did not load");
            return None;
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        let f = unsafe { GetProcAddress(module, c"CaptureNextFrame".as_ptr().cast()) }?;
        tracing::info!(dll = %path.display(), frames = ?frames(), "PIX capturer loaded");
        // SAFETY: PIX's `CaptureNextFrame(file name, frame count)`.
        Some(unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, CaptureNextFrame>(f) })
    });
}

/// At the present of frame `frame`: asks for the next frame's capture when it is listed.
pub(crate) fn presented(frame: u64) {
    let Some(Some(capture)) = CAPTURE.get() else { return };
    if !frames().contains(&(frame + 1)) {
        return;
    }
    let dir = std::env::var_os("VICTORY_CAPTURE").map_or_else(std::env::temp_dir, PathBuf::from);
    let file = dir.join(format!("pix-{}.wpix", frame + 1));
    let wide = file.as_os_str().encode_wide_nul();
    // SAFETY: a NUL-terminated path.
    let hr = unsafe { capture(wide.as_ptr(), 1) };
    tracing::info!(file = %file.display(), hr = format_args!("{hr:#x}"), "PIX capture asked for");
}

trait WideNul {
    fn encode_wide_nul(&self) -> Vec<u16>;
}

impl WideNul for std::ffi::OsStr {
    fn encode_wide_nul(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain(Some(0)).collect()
    }
}
