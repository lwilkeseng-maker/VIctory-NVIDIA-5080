# Plan: understand the console from the GDK, translate fully to NVIDIA, test, then speed

Written 2026-11-29 on `trustno1-rtx5080-native-rt`, after runs 30-47 (HANDOFF). The GDK
(April 2026, installed at `C:\Program Files (x86)\Microsoft GDK\260400`) is used as a
**reference only**: read, notes in our own words, no text or code copied; commits that rely on it
are marked `[GDK-informed]`.

## Why this order

Fixes so far were tried one at a time against single short game runs. Indoor lighting differs
from run to run with the same settings, so those runs could not tell a fix from noise, and the
work went in circles. This plan reads first, lists every gap between what the console does and
what the layer does, fixes them by impact, and only then tests, with a method that can rank
results.

## Phase 0: groundwork (short)

1. Park the open work: `VICTORY_NAN_GUARD_CS` (compute image stores: NaN to 0) stays opt-in
   until phase 3 measures it. Known: with both NaN guards the wardrobe streaks and the black
   holes go (run WW); clamping infinity too gave a white world-load (fixed in the opt-in, not yet
   re-checked).
2. Test harness: menu keys only (the story plays itself through the bedroom, the deck, the drive
   and the gun shop), fixed capture frames, `VICTORY_DUMP_TARGETS` at chosen frames.
3. Tools on this PC:
   - **PIX on Windows** (free, separate download, the user installs it): GPU captures of the
     layer's own D3D12 frames, every pass and buffer, NaN finding, shader stepping. Replaces most
     blind runs.
   - GDK PC tools for offline checks (kept out of the repo): Scarlett `dxc.exe -dumpbin` (the
     title's shader binaries listed officially, to check our decoder), `xg_xs.dll` (Series texture
     layouts, to check our detiling), `BCPack.dll` / `XBTC.exe` (texture compression, to check our
     decoder), `xdxrofflinebvh.dll` (the console's BVH layout).

## Phase 1: read and map (the GDK, scoped)

About 700 of the kit's ~8,000 pages matter for running the title on PC. Read them in this order
and write `docs/gdk-map.md`: one row per console feature, in our own words, with what it does,
where the layer handles it (file / function), status (exact / approximate / missing / ignored),
and how it is checked.

| Order | Material | Pages | Looking for |
|---|---|---|---|
| 1 | Graphics guides: overviews, whitepapers, new features (ray tracing), d3d12x | ~97 | How the console GPU and runtime differ from PC |
| 2 | Xbox D3D12 reference `d3d12_xs` (Series) and `d3d12_x` | ~690 | Every Xbox-only method, struct, enum and command packet |
| 3 | Hardware notes: ray tracing hardware design, wave64, shader compiler options (IEEE / denormal / NaN rules) | ~20 | Exact semantics the translator must keep |
| 4 | Console memory, storage, audio | ~50 | What the HLE side must match |

Cross-check against what the title actually calls (run logs) to rank gaps. Already known:

- `DeserializeGraphicsPipelineStateX` / `DeserializeComputePipelineStateX`: refused (16,384+ and
  2,048+ calls a run); the title falls back, but confirm nothing is lost.
- `CreateComputePipelineStateX`: console extensions ignored.
- Xbox-only command list calls (`ResourceBarrierX`, `SyncTopOfPipeX`, `SyncBottomOfPipeX`,
  `Write32BitValueBottomOfPipe2X`, `PrefetchMemoryX`, `SetShaderScratchSpaceX`, `DriverHintX`,
  `SetComputeShaderLaunchParametersX`, `OMSetSampleMaskX`, ...): which the title uses, what each
  does in the layer.
- Sampler extensions (`CreateSamplerX`), border colour table.
- "Buffer views off their copy's elements: refused, read zeros" (296 log lines a run): which
  views, and whether lighting reads them.
- The 84 `shortcut:` notes in `crates/victory-gpu/src`: each against the GDK.

## Phase 2: translate fully to NVIDIA (by visual impact)

1. **NaN sources**: find which compute programs store NaN (PIX), fix the translation at the
   source; the guard stays only as a safety net.
2. **64-lane console waves on 32-lane NVIDIA waves**: 41 compute programs run on APPROXIMATE
   forms (each half-wave its own result), among them the light-probe shading, lamp clustering,
   material binning, sun shadow masks and denoise statistics. The allow-listed wave-wide form is
   exact for 35 of them but halves the frame rate and hung the card in one run. Build the general
   exact form: each host lane runs two console lanes (64 lanes in a 32-lane wave), no barriers,
   no hangs. Then the 2 LDS-full triangle collectors.
3. **Phase 1 gaps**, worst first.
4. **Ray tracing**: keep nearest-first any-hit [GDK-informed]; check the GI hit data against the
   console's walk on the same frame (PIX), finish the screen probes.
5. **Remaining shaders**: mesh programs over 32 KiB (71), GS voxelize (195), if the title asks
   for them.

Each fix: census (`victory translate --validate`), tests, an offline check where a GDK tool
applies, then phase 3's method.

## Phase 3: testing that can rank results

- Fixed scenes from the story's own path: house exterior, bedroom first person, wake-up
  cutscene (wardrobe), deck, drive, gun shop. Captures at the same story moments.
- Three runs per setting (indoor light varies run to run), compared with the RT-off stand-in
  and the console's own GI walk (`VICTORY_NATIVE_RT_GI=console`).
- Metrics: pure-black %, white %, luma, white-out frames, plus side-by-side images for the user.
- PIX captures for anything still wrong, pass by pass.
- The user's walk (front room, gun shop) as the last check.

## Phase 4: frame rate

Release build, one fix at a time, measured. The limit is the CPU thread that prepares each frame
(32-37 ms a frame, GPU 1-8 ms). Port foxhound's fixes individually (no bulk merge across the fork
boundary): fixed sampler order (pipelines compiled once, not every start), single-channel textures
uploaded only when changed, freeing objects on their own thread, write-fault handler without
`VirtualQuery`, plane uploads without the remap lock, textures in PC memory when the card is
full; then our own profiling.
