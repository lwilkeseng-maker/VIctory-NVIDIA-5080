//! What state the card is given again costs, on this machine: the CPU time of
//! recording each kind of call, and the card time of a list of small draws
//! with and without the state calls a draw repeats (the same viewport,
//! scissor, topology, stencil reference, blend factor, vertex buffers, root
//! views and an unchanged block of root constants before every draw), and of
//! texture transitions recorded one call each against the same in one call.
//! Also the costs on the CPU of the interface casts, uncontended locks and
//! atomic exchanges of one word from many threads that list translation
//! makes. Ignored by default; run it with
//! `cargo test -p victory-gpu --release --lib draw::bench -- --ignored --nocapture`.
//! It needs no title files and records on the first adapter (the card).

use std::time::Instant;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, PCSTR, s};

const DRAWS: u32 = 10_000;
const RUNS: usize = 7;

const SHADERS: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), RootConstants(num32BitConstants=16, b1), SRV(t0), SRV(t1)"
cbuffer A : register(b0) { uint4 a[4]; };
cbuffer B : register(b1) { uint4 b[4]; };
ByteAddressBuffer t0 : register(t0);
ByteAddressBuffer t1 : register(t1);
[RootSignature(RS)]
float4 vs(uint v : SV_VertexID) : SV_Position {
float x = float(a[0].x + b[0].x + t0.Load(0) + t1.Load(0)) * 1e-9;
float2 p = float2((v & 1) ? 0.02 : 0.0, (v & 2) ? 0.02 : 0.0) - 0.5 + x;
return float4(p, 0.5, 1);
}
float4 ps() : SV_Target { return float4(1, 0.5, 0.25, 1); }
"#;

fn compile(entry: &str, target: &str) -> Vec<u8> {
    let entry = std::ffi::CString::new(entry).unwrap();
    let target = std::ffi::CString::new(target).unwrap();
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the source and names outlive the call.
    unsafe {
        D3DCompile(
            SHADERS.as_ptr().cast(),
            SHADERS.len(),
            s!("bench"),
            None,
            None,
            PCSTR(entry.as_ptr().cast()),
            PCSTR(target.as_ptr().cast()),
            0,
            0,
            &mut code,
            None,
        )
        .unwrap();
        let code = code.unwrap();
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()).to_vec()
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "benchmark; see the module notes"]
fn bench_repeated_state() {
    // SAFETY: plain D3D12 object creation with valid descriptions; every
    // object outlives the lists recorded and run below, which are waited for.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter = factory.EnumAdapters(0).unwrap();
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            eprintln!("no adapter");
            return;
        }
        let device = device.unwrap();
        let name = adapter.GetDesc().map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_owned()).unwrap_or_default();
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let frequency = queue.GetTimestampFrequency().unwrap() as f64;
        let (vs, ps) = (compile("vs", "vs_5_1"), compile("ps", "ps_5_1"));
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).unwrap();
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).unwrap();
        let texture = |state: D3D12_RESOURCE_STATES| {
            let mut out: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 256,
                        Height: 256,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut out,
                )
                .unwrap();
            out.unwrap()
        };
        let target = texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        let others: Vec<ID3D12Resource> = (0..4).map(|_| texture(D3D12_RESOURCE_STATE_RENDER_TARGET)).collect();
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .unwrap();
        let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);
        let buffer = {
            let mut out: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 1 << 16,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
                .unwrap();
            out.unwrap()
        };
        let gpu = buffer.GetGPUVirtualAddress();
        let stamps: ID3D12QueryHeap = {
            let mut heap: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut heap)
                .unwrap();
            heap.unwrap()
        };
        let back = {
            let mut out: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 16,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut out,
                )
                .unwrap();
            out.unwrap()
        };
        let viewport = D3D12_VIEWPORT { Width: 256.0, Height: 256.0, MaxDepth: 1.0, ..Default::default() };
        let scissor = RECT { left: 0, top: 0, right: 256, bottom: 256 };
        let vb = [D3D12_VERTEX_BUFFER_VIEW { BufferLocation: gpu, SizeInBytes: 4096, StrideInBytes: 16 }; 2];
        let same = [7u32; 16];
        let mut submitted = 0u64;

        // One list: card ms between its timestamps, CPU ms recording it.
        let mut run = |body: &dyn Fn(&ID3D12GraphicsCommandList)| -> [f64; 2] {
            allocator.Reset().unwrap();
            list.Reset(&allocator, None).unwrap();
            let recording = Instant::now();
            list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[viewport]);
            list.RSSetScissorRects(&[scissor]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.SetGraphicsRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetGraphicsRoot32BitConstants(1, 16, same.as_ptr().cast(), 0);
            list.SetGraphicsRootShaderResourceView(2, gpu);
            list.SetGraphicsRootShaderResourceView(3, gpu + 256);
            body(&list);
            list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &back, 0);
            list.Close().unwrap();
            let recorded = recording.elapsed().as_secs_f64() * 1e3;
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            submitted += 1;
            queue.Signal(&fence, submitted).unwrap();
            fence.SetEventOnCompletion(submitted, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let t = std::slice::from_raw_parts(data.cast::<u64>(), 2);
            let card = t[1].saturating_sub(t[0]) as f64 / frequency * 1e3;
            back.Unmap(0, None);
            [card, recorded]
        };
        let lean = |l: &ID3D12GraphicsCommandList| {
            for i in 0..DRAWS {
                let words = [i; 16];
                l.SetGraphicsRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
        };
        let repeated = |l: &ID3D12GraphicsCommandList| {
            for i in 0..DRAWS {
                let words = [i; 16];
                l.SetGraphicsRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                l.SetGraphicsRoot32BitConstants(1, 16, same.as_ptr().cast(), 0);
                l.SetGraphicsRootShaderResourceView(2, gpu);
                l.SetGraphicsRootShaderResourceView(3, gpu + 256);
                l.IASetVertexBuffers(0, Some(&vb));
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l.RSSetViewports(&[viewport]);
                l.RSSetScissorRects(&[scissor]);
                l.OMSetStencilRef(0);
                l.OMSetBlendFactor(Some(&[1.0; 4]));
                l.DrawInstanced(3, 1, 0, 0);
            }
        };
        let only_roots = |l: &ID3D12GraphicsCommandList| {
            for i in 0..DRAWS {
                let words = [i; 16];
                l.SetGraphicsRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                l.SetGraphicsRoot32BitConstants(1, 16, same.as_ptr().cast(), 0);
                l.SetGraphicsRootShaderResourceView(2, gpu);
                l.SetGraphicsRootShaderResourceView(3, gpu + 256);
                l.DrawInstanced(3, 1, 0, 0);
            }
        };
        let only_fixed = |l: &ID3D12GraphicsCommandList| {
            for i in 0..DRAWS {
                let words = [i; 16];
                l.SetGraphicsRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                l.IASetVertexBuffers(0, Some(&vb));
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l.RSSetViewports(&[viewport]);
                l.RSSetScissorRects(&[scissor]);
                l.OMSetStencilRef(0);
                l.OMSetBlendFactor(Some(&[1.0; 4]));
                l.DrawInstanced(3, 1, 0, 0);
            }
        };
        let transition = |r: &ID3D12Resource, from, to| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(r),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: from,
                    StateAfter: to,
                }),
            },
            ..Default::default()
        };
        const GROUPS: u32 = 2000;
        let (rt, sr) = (D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        let apart = |l: &ID3D12GraphicsCommandList| {
            for _ in 0..GROUPS {
                for (from, to) in [(rt, sr), (sr, rt)] {
                    for o in &others {
                        l.ResourceBarrier(&[transition(o, from, to)]);
                    }
                    l.DrawInstanced(3, 1, 0, 0);
                }
            }
        };
        let together = |l: &ID3D12GraphicsCommandList| {
            for _ in 0..GROUPS {
                for (from, to) in [(rt, sr), (sr, rt)] {
                    let all: Vec<_> = others.iter().map(|o| transition(o, from, to)).collect();
                    l.ResourceBarrier(&all);
                    l.DrawInstanced(3, 1, 0, 0);
                }
            }
        };
        let cases: [(&str, &dyn Fn(&ID3D12GraphicsCommandList)); 6] = [
            ("lean: root constants + draw", &lean),
            ("+ 10 repeated state calls a draw", &repeated),
            ("+ repeated root args only (constants, 2 SRVs)", &only_roots),
            ("+ repeated fixed-function state only (VB, topology, viewport, scissor, stencil, blend)", &only_fixed),
            ("4 transitions, one call each, then a draw (x2 x2000)", &apart),
            ("4 transitions in one call, then a draw (x2 x2000)", &together),
        ];
        for (_, body) in &cases {
            run(*body);
        }
        let mut times: Vec<Vec<[f64; 2]>> = vec![Vec::new(); cases.len()];
        for _ in 0..RUNS {
            for (i, (_, body)) in cases.iter().enumerate() {
                times[i].push(run(*body));
            }
        }
        println!("{name}: {DRAWS} draws a list, median of {RUNS}");
        for (i, (what, _)) in cases.iter().enumerate() {
            let card = median(times[i].iter().map(|t| t[0]).collect());
            let cpu = median(times[i].iter().map(|t| t[1]).collect());
            println!("  {what}: card {card:.3} ms, recording {cpu:.3} ms");
        }

        // The CPU alone, per call.
        const CALLS: u32 = 200_000;
        let per = |what: &str, body: &dyn Fn(&ID3D12GraphicsCommandList)| {
            let mut best = f64::MAX;
            for _ in 0..5 {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                list.SetGraphicsRootSignature(&root);
                let t = Instant::now();
                body(&list);
                best = best.min(t.elapsed().as_secs_f64() * 1e9 / f64::from(CALLS));
                list.Close().unwrap();
            }
            println!("  {what}: {best:.1} ns a call");
        };
        println!("recording alone, {CALLS} calls:");
        per("SetGraphicsRoot32BitConstants (16 words)", &|l| {
            for _ in 0..CALLS {
                l.SetGraphicsRoot32BitConstants(1, 16, same.as_ptr().cast(), 0);
            }
        });
        per("SetGraphicsRootShaderResourceView", &|l| {
            for _ in 0..CALLS {
                l.SetGraphicsRootShaderResourceView(2, gpu);
            }
        });
        per("IASetVertexBuffers (2 views)", &|l| {
            for _ in 0..CALLS {
                l.IASetVertexBuffers(0, Some(&vb));
            }
        });
        per("RSSetViewports (1)", &|l| {
            for _ in 0..CALLS {
                l.RSSetViewports(&[viewport]);
            }
        });
        per("IASetPrimitiveTopology", &|l| {
            for _ in 0..CALLS {
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            }
        });
        per("OMSetStencilRef", &|l| {
            for _ in 0..CALLS {
                l.OMSetStencilRef(0);
            }
        });
        per("cast to ID3D12GraphicsCommandList7", &|l| {
            for _ in 0..CALLS {
                std::hint::black_box(l.cast::<ID3D12GraphicsCommandList7>().ok());
            }
        });
        per("compare of 16 words before a send (no call)", &|_| {
            let mut last = [0u32; 16];
            for i in 0..CALLS {
                let words = [i & 1; 16];
                if std::hint::black_box(&last) != &words {
                    last = words;
                }
            }
            std::hint::black_box(last);
        });
        let m = std::sync::Mutex::new(0u64);
        per("uncontended Mutex lock + unlock", &|_| {
            for _ in 0..CALLS {
                *std::hint::black_box(&m).lock().unwrap() += 1;
            }
        });
    }

    // One word many threads exchange the same value into (`FRAME.swap`),
    // against a load first.
    use std::sync::atomic::{AtomicU64, Ordering};
    static WORD: AtomicU64 = AtomicU64::new(0);
    for guarded in [false, true] {
        const PER: u64 = 1_000_000;
        let t = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(|| {
                    let mut firsts = 0u64;
                    for _ in 0..PER {
                        let first = if guarded {
                            WORD.load(Ordering::Relaxed) != 5 && WORD.swap(5, Ordering::Relaxed) != 5
                        } else {
                            WORD.swap(5, Ordering::Relaxed) != 5
                        };
                        firsts += u64::from(first);
                    }
                    std::hint::black_box(firsts);
                });
            }
        });
        let ns = t.elapsed().as_secs_f64() * 1e9 / PER as f64;
        println!(
            "12 threads, the same value into one word, {}: {ns:.1} ns a call on each thread",
            if guarded { "load first" } else { "exchange always" }
        );
    }
}
