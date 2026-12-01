//! What an alias copy ([`super::alias`]) costs the card, through a buffer
//! as it is recorded and straight from texture to texture
//! (`VICTORY_ALIAS_DIRECT`), and whether the straight copy gives the same
//! texels. The title's pairs are all R32_UINT textures its compute shaders
//! write, read through R9G9B9E5_SHAREDEXP views (the timing run of
//! 2026-11-30: 82 copies a frame, 3.2 ms; 1706x960 the most common size).
//! Direct3D's format conversion rules (Direct3D 10.1's, which 12 keeps)
//! let a copy go between those two formats as they are.
//!
//! Run by name, no game needed:
//! `cargo test -p victory-gpu --profile diag --lib -- --ignored alias_copy --nocapture`

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use crate::host::transition;

/// The most common size in the timing run, and its copies a frame.
const WIDTH: u32 = 1706;
const HEIGHT: u32 = 960;
const COPIES: u32 = 82;

fn texture(device: &ID3D12Device, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(WIDTH),
        Height: HEIGHT,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain texture creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.unwrap();
    out.unwrap()
}

fn buffer(device: &ID3D12Device, size: u64, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain buffer creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.unwrap();
    out.unwrap()
}

fn whole(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    }
}

fn rows(buffer: &ID3D12Resource, footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
    }
}

struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    submitted: u64,
    event: windows::Win32::Foundation::HANDLE,
    /// Written as R32_UINT (shader-writable, as the title's), read as
    /// R9G9B9E5_SHAREDEXP, and the buffer between them.
    written: ID3D12Resource,
    read: ID3D12Resource,
    through: ID3D12Resource,
    footprints: [D3D12_PLACED_SUBRESOURCE_FOOTPRINT; 2],
    bytes: u64,
    stamps: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// Messages of the debug layer, if it was asked for and is there.
    messages: Option<ID3D12InfoQueue>,
}

impl Rig {
    /// The default adapter; `None` without one. `debug`: with the debug
    /// layer, if it is installed.
    fn new(debug: bool) -> Option<Self> {
        // SAFETY: plain object creation on a device of our own.
        unsafe {
            if debug {
                let mut layer: Option<ID3D12Debug> = None;
                if D3D12GetDebugInterface(&mut layer).is_ok()
                    && let Some(layer) = layer
                {
                    layer.EnableDebugLayer();
                }
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            let device = device?;
            let messages = debug.then(|| device.cast::<ID3D12InfoQueue>().ok()).flatten();
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            let written = texture(
                &device,
                DXGI_FORMAT_R32_UINT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let read = texture(&device, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            let mut footprints = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
            let mut bytes = [0u64; 2];
            for (i, t) in [&written, &read].into_iter().enumerate() {
                let d = t.GetDesc();
                device.GetCopyableFootprints(&d, 0, 1, 0, Some(&mut footprints[i]), None, None, Some(&mut bytes[i]));
            }
            assert_eq!(bytes[0], bytes[1], "the two formats lay out alike");
            let through = buffer(&device, bytes[0], D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(&device, bytes[0].max(16), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut stamps: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)
                .ok()?;
            Some(Self {
                device,
                queue,
                allocator,
                list,
                fence,
                submitted: 0,
                event,
                written,
                read,
                through,
                footprints,
                bytes: bytes[0],
                stamps: stamps?,
                back,
                messages,
            })
        }
    }

    /// Closes the open list, runs it, waits for the card and opens it again.
    fn finish(&mut self) {
        self.submitted += 1;
        // SAFETY: our list, queue and fence; the allocator is reset only
        // after the card finished everything recorded from it.
        unsafe {
            self.list.Close().unwrap();
            let run: ID3D12CommandList = self.list.cast().unwrap();
            self.queue.ExecuteCommandLists(&[Some(run)]);
            self.queue.Signal(&self.fence, self.submitted).unwrap();
            self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
            WaitForSingleObject(self.event, INFINITE);
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
        }
    }

    /// Fills the written texture with a pattern of words (all 32 bits of
    /// each in use) through an upload buffer; the words, by row.
    fn fill(&mut self) -> Vec<u32> {
        let f = self.footprints[0];
        let pitch = f.Footprint.RowPitch as usize / 4;
        let words: Vec<u32> = (0..pitch * HEIGHT as usize)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_left(7) ^ 0x9e37_79b9)
            .collect();
        let upload = buffer(&self.device, self.bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        // SAFETY: a mapped upload buffer of `bytes` bytes; an open list.
        unsafe {
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast::<u32>(), words.len().min(self.bytes as usize / 4));
            upload.Unmap(0, None);
            let l = &self.list;
            l.ResourceBarrier(&[transition(&self.written, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)]);
            l.CopyTextureRegion(&whole(&self.written), 0, 0, 0, &rows(&upload, f), None);
            l.ResourceBarrier(&[transition(&self.written, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        self.finish();
        words
    }

    /// Records one alias copy as `super::alias` does (`direct` false: the
    /// texels through the buffer, which rests in the common state) or
    /// straight, with the moves of both textures to the copy states and
    /// back to the states they are used in.
    fn record(&self, direct: bool) {
        let (common, source, dest) =
            (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        let (unordered, shader) = (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        let l = &self.list;
        // SAFETY: an open list and live resources in the states named.
        unsafe {
            l.ResourceBarrier(&[transition(&self.written, unordered, source)]);
            l.ResourceBarrier(&[transition(&self.read, shader, dest)]);
            if direct {
                l.CopyTextureRegion(&whole(&self.read), 0, 0, 0, &whole(&self.written), None);
            } else {
                l.ResourceBarrier(&[transition(&self.through, common, dest)]);
                l.CopyTextureRegion(&rows(&self.through, self.footprints[0]), 0, 0, 0, &whole(&self.written), None);
                l.ResourceBarrier(&[transition(&self.through, dest, source)]);
                l.CopyTextureRegion(&whole(&self.read), 0, 0, 0, &rows(&self.through, self.footprints[1]), None);
                l.ResourceBarrier(&[transition(&self.through, source, common)]);
            }
            l.ResourceBarrier(&[transition(&self.read, dest, shader)]);
            l.ResourceBarrier(&[transition(&self.written, source, unordered)]);
        }
    }

    /// [`COPIES`] copies timed on the card: microseconds a copy.
    fn batch(&mut self, direct: bool) -> f64 {
        // SAFETY: an open list; our query heap.
        unsafe { self.list.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0) };
        for _ in 0..COPIES {
            self.record(direct);
        }
        // SAFETY: as above; the read-back buffer is in the copy destination state.
        unsafe {
            self.list.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            self.list.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
        }
        self.finish();
        let ticks = self.read_back(2);
        // SAFETY: a plain query of our queue.
        let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
        ticks[1].saturating_sub(ticks[0]) as f64 * 1e6 / frequency as f64 / f64::from(COPIES)
    }

    /// The first `n` 64-bit words of the read-back buffer.
    fn read_back(&self, n: usize) -> Vec<u64> {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer the finished list wrote.
        unsafe {
            self.back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: n * 8 }), Some(&mut data)).unwrap();
            let words = std::slice::from_raw_parts(data.cast::<u64>(), n).to_vec();
            self.back.Unmap(0, None);
            words
        }
    }

    /// The read texture's texels after one copy (`direct` or not), by row,
    /// as 32-bit words.
    fn copied(&mut self, direct: bool) -> Vec<u32> {
        self.record(direct);
        let (shader, source) = (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
        // SAFETY: an open list and live resources in the states named.
        unsafe {
            self.list.ResourceBarrier(&[transition(&self.read, shader, source)]);
            self.list.CopyTextureRegion(&rows(&self.back, self.footprints[1]), 0, 0, 0, &whole(&self.read), None);
            self.list.ResourceBarrier(&[transition(&self.read, source, shader)]);
        }
        self.finish();
        let words = self.read_back(self.bytes as usize / 8);
        words.iter().flat_map(|w| [*w as u32, (*w >> 32) as u32]).collect()
    }

    /// The debug layer's errors and corruption messages since the start.
    fn errors(&self) -> Vec<String> {
        let Some(q) = &self.messages else { return Vec::new() };
        let mut out = Vec::new();
        // SAFETY: the info queue's own buffers, sized as it asks.
        unsafe {
            for i in 0..q.GetNumStoredMessages() {
                let mut len = 0usize;
                if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
                    continue;
                }
                let mut room = vec![0u64; len.div_ceil(8)];
                let message = room.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if q.GetMessage(i, Some(message), &mut len).is_ok()
                    && matches!((*message).Severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION)
                {
                    let text = std::ffi::CStr::from_ptr((*message).pDescription.cast());
                    out.push(text.to_string_lossy().into_owned());
                }
            }
        }
        out
    }
}

/// The two ways' cost on the card, and the straight copy's texels against
/// the buffered one's.
#[test]
#[ignore = "a measurement on the card: run it by name with --ignored --nocapture"]
fn alias_copy_cost() {
    let Some(mut rig) = Rig::new(false) else {
        eprintln!("no hardware adapter; skipped");
        return;
    };
    let words = rig.fill();
    // The first batch of each pays for whatever the driver does at first use.
    rig.batch(false);
    rig.batch(true);
    for (name, direct) in [("through a buffer (as recorded)", false), ("straight (VICTORY_ALIAS_DIRECT)", true)] {
        let mut runs: Vec<f64> = (0..3).map(|_| rig.batch(direct)).collect();
        runs.sort_by(f64::total_cmp);
        eprintln!(
            "alias copy {WIDTH}x{HEIGHT} R32_UINT -> R9G9B9E5_SHAREDEXP, {name}: {:.1} microseconds a copy \
             ({:.2} ms for {COPIES}; the three: {:.1}, {:.1}, {:.1})",
            runs[0],
            runs[0] * f64::from(COPIES) / 1e3,
            runs[0],
            runs[1],
            runs[2]
        );
    }
    let (buffered, straight) = (rig.copied(false), rig.copied(true));
    let pitch = rig.footprints[0].Footprint.RowPitch as usize / 4;
    let row = |w: &[u32], y: usize| w[y * pitch..y * pitch + WIDTH as usize].to_vec();
    for y in 0..HEIGHT as usize {
        assert_eq!(row(&buffered, y), row(&words, y), "the buffered copy keeps the texels (row {y})");
        assert_eq!(row(&straight, y), row(&words, y), "the straight copy keeps the texels (row {y})");
    }
    eprintln!("both copies give the written words, bit for bit");
}

/// The straight copy under the debug layer: no error, the same texels.
/// Skipped without the debug layer (Graphics Tools).
#[test]
#[ignore = "a check on the card under the debug layer: run it by name with --ignored --nocapture"]
fn alias_copy_direct_is_valid() {
    let Some(mut rig) = Rig::new(true) else {
        eprintln!("no hardware adapter; skipped");
        return;
    };
    if rig.messages.is_none() {
        eprintln!("no debug layer; skipped");
        return;
    }
    let words = rig.fill();
    let straight = rig.copied(true);
    let errors = rig.errors();
    assert!(errors.is_empty(), "the debug layer: {errors:#?}");
    let pitch = rig.footprints[0].Footprint.RowPitch as usize / 4;
    for y in 0..HEIGHT as usize {
        assert_eq!(straight[y * pitch..y * pitch + WIDTH as usize], words[y * pitch..y * pitch + WIDTH as usize], "row {y}");
    }
    eprintln!("the debug layer took the straight copy without a word, and it keeps the texels");
}

/// The pairs a straight alias copy takes: the title's, either way (as
/// upstream's `direct`); formats of one width the rules do not pair go
/// through the buffer.
#[test]
fn straight_pairs() {
    use super::straight_pair;
    assert!(straight_pair(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
    assert!(straight_pair(DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
    assert!(straight_pair(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_UINT));
    assert!(!straight_pair(DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
    assert!(!straight_pair(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R16G16_FLOAT));
    assert!(!straight_pair(DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM));
}
