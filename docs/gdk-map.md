# GDK map: console features against the layer

Phase 1 of `docs/plan-gdk-to-nvidia.md`. Written 2026-11-29 from the April 2026 GDK (installed at
`C:\Program Files (x86)\Microsoft GDK\260400`), **reference only**: our own words, no text or
code from the kit. Status: exact / approximate / ignored (harmless or not) / missing.

## Method tables (checked slot by slot against the Scarlett header's function tables)

The layer wires the console's COM-like objects by table slot; the slots were inferred from the
title's calls. Each wired slot was compared with the name the GDK's own table gives that slot
(the title's lists and queues are the "newer" layout, with two more entries early on; its list
table also has one entry more than the April 2026 table before `Barrier`).

| Object | Result |
|---|---|
| Device (`device.rs`) | Every wired slot matches its name. `CreateGraphicsPipelineStateX` (extended descs) is not wired and never called. |
| Command list (`list.rs`) | Every wired slot matches. Ignored on purpose: the root-signature setters (bound at draw time), `SetPixelShaderDepthForceZOrderX` (PC drivers order the depth test themselves), `RSSetShadingRate` (full rate: costlier, not wrong). `0x470` (was "unknown") is `OMSetSampleMaskX(u64)`, the per-quad sample mask: never called in a run (run P2 logged none). |
| Command queue (`queue.rs`) | Every wired slot matches (`PresentX` 0x100, `Signal2X` 0x110, `ExecuteCommandLists2X` 0x118, the page-mapping batch 0xf8). `SetHDRToneMapperX` (display tone curve) is not wired and never called. The table has 36 slots; the April 2026 queue has 38 (`EnableLiveDebuggingX`, `WaitX` past the end): never called. |

Unwired slots log "method not implemented" and fail; no run has logged one.

## Pipelines

| Feature | Layer | Status |
|---|---|---|
| Stream pipelines (`CreatePipelineState`) | `pipeline::create_stream`, subobjects 0-24 sized; console-only subobjects 25-29 (pixel-shader options, depth-stencil options, shader limits, tessellation, compute limits) stop the parse | Exact for what the title passes (no "unknown size" warning in any run) |
| Depth-stencil options (separate stencil test / op reference values, back-face masks) | not read | Never passed by the title (no stream warning, no extended create) |
| `CreateComputePipelineStateX` | extensions ignored (shader limits) | Harmless: limits are scheduling hints |
| `DeserializeGraphicsPipelineStateX` / `DeserializeComputePipelineStateX` (precompiled hardware code plus register packet) | refused (`E_NOTIMPL`), 16,384+ / 2,048+ calls a run | The title falls back to creating each from its description: only the 2 draws a frame left out on purpose are dropped |
| Static samplers' driver order | fixed order every run (`pipeline::samplers`, port of foxhound) | Pipelines with static samplers cached again (were compiled every start) |

## Shaders (where the picture problems are)

| Feature | Layer | Status |
|---|---|---|
| GFX10 instruction semantics | `victory-shader` | Legacy multiplies, clamp (saturate: NaN to 0) exact |
| NaN in output | `VICTORY_NAN_GUARD`, `VICTORY_NAN_GUARD_CS` on by default | Guarded (black holes and wardrobe streaks gone, run XX); the programs that make NaN are not found yet (needs PIX analysis: Developer Mode) |
| Wave64 programs on 32-lane NVIDIA waves | exact where lanes stay in their half; else retry forms | **Approximate for 41 compute programs** (light-probe shading, lamp clustering, material binning, shadow masks, denoise statistics, ...). The allow-listed wave-wide form is exact for 35 but halves the frame rate and hung the card with DLSS off. Needs a general exact form (two console lanes per host lane). |
| Ray tracing (XDXR walks) | DXR 1.1 ray queries, nearest-first any-hit [GDK-informed] | 714/716 walks on hardware; hit identifiers (instance / geometry / primitive / barycentrics) match the console's conventions (GDK hardware notes, traversal header) |
| Mesh programs over 32 KiB of output | emitted with lowered maxima | 71 fire / decal ped variants over D3D12's limit |
| Merged GS (voxelize) | not supported | 195 programs, never asked for in play |

## Memory and resources

| Feature | Layer | Status |
|---|---|---|
| Buffer views not on an element of their copy | a copy of their own bytes (`shadow::exact`), synced both ways | ~1.4 a frame; fine |
| Pages shaders read before the host has them | made on demand, 128 a frame | A burst at world load (2,000-3,800 pages read as 0 for a few frames); rare later |
| Texture layouts / BCPack | `victory-formats` | To check offline with the GDK's `xg_xs.dll` / `BCPack.dll` (not done yet) |

## Tools on this PC (GDK and PIX)

- PIX on Windows 2611.19: `VICTORY_PIX_FRAMES` writes captures (works); reading them back with
  `pixtool` needs Windows Developer Mode.
- Scarlett `dxc.exe -dumpbin`: the title's shader binaries listed officially.
- `xg_xs.dll`, `BCPack.dll`, `XBTC.exe`, `xdxrofflinebvh.dll`: offline references.
