# foxhound survey, 2026-11-30: what came after the v0.8 we ported

Goal measured against: 20 fps indoors and outdoors without frame generation on an RTX 5080
16 GB and a Ryzen 7 9800X3D (Series X profile, 1440p, DLSS Quality), then 30. Our state
(HANDOFF T7.12, runs 121-133): the submitting thread works 45-50 ms a frame indoors (with
`VICTORY_TAKE_FINE` ~18.6 fps), the card's lists 35-49 ms indoors and ~58 ms outdoors.

## Where foxhound lives

- Repository: [readmet3xt-lab/foxhound](https://github.com/readmet3xt-lab/foxhound), not a
  GitHub fork of anything (its own line off VIctory), GPL-3.0-or-later (`LICENSE` is the GPL
  v3 text, `Cargo.toml` says `GPL-3.0-or-later`). No other repository by that name is credited
  in this tree; the launcher here is still called `scripts/play-foxhound.ps1` after it.
- Releases: v0.2.0-pre.3 (11-27), pre.4 (11-27), pre.5 (11-28), **v0.8** (11-28, commit
  `4349ab56`), **v0.8.1** (11-29, `6c67166d`), **v0.8.2** (11-30, `c4fc9437`, the latest).
  `main` is at `72811751` (launcher only after v0.8.2).
- What we took (HANDOFF T7.1, run 58, run 66): pre.3/pre.4 (the 64-lane blocks, launcher
  switches `VICTORY_FAULT_UNLOCKED`, `VICTORY_STORE_BESIDE`, `VICTORY_GUARD_HOT`,
  `VICTORY_HELPER_PRIORITY`, texture passes) and v0.8 itself (`4349ab56`: `OPEN_DONE`
  fault-wait, `VICTORY_PLANE_SAME`/`VICTORY_PLANE_PIN`, `VICTORY_ROOM_REAL`, the dist profile,
  `victory-bury`). So "since our port" is v0.8 -> v0.8.1 -> v0.8.2, plus open pull requests.
- Read through `gh` and a read-only fetch into `refs/foxhound/*` (local refs only, not
  committed): nothing of it was built or run.

Their test PC throughout: RTX 4070 SUPER 12 GB + Ryzen 7 7800X3D, 1440p, Series X, DLSS
Quality; the open PRs by Grein: RTX 4070 + Ryzen 5 5600X, Series S, DLSS Quality + frame
generation, with `VICTORY_SUBMIT_SPLIT`, `VICTORY_ASK_FIRST`, `VICTORY_OFF_LINE` on.

## Changes since v0.8

"Have" = in this tree (grep for its switch or function). Expected effect is ours, not theirs.

### v0.8.1 (`6c67166d`, one squashed commit)

| Change | Their claim | Have? | Expected here | Risk |
|---|---|---|---|---|
| PR #36 (Dilim0n): CPU hot-path batching: `VICTORY_THIN` descriptor tables in one `CopyDescriptors` per table, batched slot releases and resource retirements, a free-run search, `ID3D12GraphicsCommandList6` kept per list, address hashing for a list's states and twins, upload buffers pooled by size, the journal looked up in O(1) for small ranges, reused buffers in `writes_into` | Opening, 80 s: median frame 36.8 -> 33.5 ms, submitting thread 30.0 -> 28.8 ms, frames over 50 ms 102 -> 87 (4070 SUPER, Series X). Their own (RTX 5060 8 GB, Ryzen 5 5500): freezes of 0.9-1.7 s gone | Partly: `release_dynamic_batch` only | ~1 ms of the submitting thread at most (their own split: 1.2 ms) | Medium-high: ~2,100 lines through `draw`, `descriptor`, `watch`, `shadow`, `send`, all of which differ here |
| PR #36: AVX2 non-temporal stores for sends with `VICTORY_SEND_WB=1` | Sends of 33-38 MB a frame 8.2-10.7 -> 3.6-4.4 ms (RTX 5060) | `VICTORY_SEND_WB` yes (off), the AVX2 copy no | Run 128: our taking of sends is 3.6-4.6 ms a frame: ~1-2 ms at best | Medium: write-back upload memory read by the card |
| PR #36: 16 MiB placed heaps for textures in PC memory | 8 GB cards: `make_host` 529 -> 78 ms per 5 s | No | None (a 16 GB card keeps textures on the card) | n/a |
| PR #23: XAsync status published before a waiter can miss it | Hang risk | Equivalent code (`xasync.rs` publishes the status first) | None | n/a |
| PR #25: shader cache keyed on `VICTORY_LOOPS_WAVE`, `VICTORY_LDS_FIRST_INIT` | Stale cache | Yes | None | n/a |
| PR #22: pipeline names hashed with fewer copies | Small | No | Pipeline creation only | Low |
| PRs #30-#32: `VICTORY_FSR_RESET`, `VICTORY_SPLIT_SUBMIT`, `VICTORY_RESIDENCY_LIMITED` (AMD RDNA2 device losses), mods folder, HDR test switches | AMD / tooling | No | None on NVIDIA | n/a |

### v0.8.2 (`c4fc9437`; commits `cdacce26`..`56a32415`)

| Change | Their claim | Have? | Expected here | Risk |
|---|---|---|---|---|
| `03ab7396` `VICTORY_HOST_FLOAT` (on by default on NVIDIA): `v_max/v_min/v_med3` as the host's FMax/FMin and a min of a max, the legacy product with one compare of its factors (`ZERO_SIGN`) | Night-city replays: the title's pipelines 50.7 -> 40.3 and 44.4 -> 36.5 ms in 2 of 4 (the other 2 fast either way); `CS_GatherRaymarchedLocalLightsClassified30` 5.0 -> 1.2 ms, `TL_PS_NoDir` 4.1 -> 0.2 ms; outputs bit-equal on the card | Mostly, as `VICTORY_FLOAT_LOOSE` bits 1/2/4 (off; T7.12: card ~10 % less). Lacked: the exact legacy zero (`ZERO_SIGN`). **Ported** as `VICTORY_FLOAT_LOOSE` bit 16 | Card time in lighting-heavy scenes (night streets, rooms with many lights): several ms of our 35-58 ms | Low-medium: retranslation (shader key); MAX_MIN/MED3 still leave a zero's sign to the host here |
| `03cd7475` `VICTORY_CARD_BATCH` (port of VIctory-NVIDIA `330d1c27`): card compares in one dispatch per resource | Compare passes 5.3 ms of card a frame before; gain not measured | Yes, on by default | None (already in) | n/a |
| `662ed959`, `1af17abf`, `56a32415`: `VICTORY_SUBMIT_SPLIT`, `VICTORY_ASK_FIRST`, `VICTORY_OFF_LINE` ported from VIctory-NVIDIA and **turned on in their launcher** | Biskwit's (4090 + 12900K): 53.1 -> 50.5 ms; foxhound did not publish its own A/B | Yes, all off. Run 132: `SUBMIT_SPLIT` alone neutral (-0.3 ms) | `ASK_FIRST` moves the 4-5 ms write-watch asking beside the planning; `OFF_LINE` 1-2 ms of slots to the sender. Worth one A/B of all three together | Low (env only); `ASK_FIRST` is read once (not A/B-able) |
| `dd8c48ab` (PR #80, Grein) `VICTORY_GUARD_BATCH` (on): a submission guards the view memory its refreshes take in one go after its asking | Guards by refreshes 156 -> 60 a frame (20 -> 7 ms, all threads), publishing 5 -> 1 ms, guard-lock waits on the submitting thread 6.2 -> 2.6 % | No | Uncertain: it moves the guarding onto the submitting thread (PR #109: 11 %, ~4.8 ms there, in a later title); our `guard()` takes blocks, has `VICTORY_GUARDS_SHORT` and lock holders, so the port is not a copy | Medium: a write to view memory missed is a stale picture |
| `e659ba8c` (Grein): refresh helper count worked out once | 0.6 % of the submitting thread | No. **Ported** (no switch: same answer, asked once) | ~0.2-0.3 ms | None |
| `85b56b99`: water without dark blocks on 32-lane cards (`VICTORY_WATER_*`) | Picture | No | Picture (our T6.12 black blocks on water), not fps | Low; translator |
| `4ec928a6`: GPU particle emitters from models translate (widened) | Picture | Not checked | Picture | Low |
| `39e33eb0` `VICTORY_UNORDERED_NOW_KB`, `16605151` `VICTORY_DYNAMIC_SLOTS`, `7e776fd6` `VICTORY_TEXTURE_BACK`, `c0409525` FG tearing / composer aside, `cdacce26` aliasing barrier for pooled textures only | Picture / capacity | Yes | None | n/a |
| `b90bb90c` texture pool tightest hole first, `97f379ee` `VICTORY_PC_HOLES` | 8 and 12 GB cards | Partly / No | None on 16 GB | n/a |
| FSR 3 frame generation, Lossless Scaling, launcher tiers (DLSS Balanced, 30 fps cap), Sony HID pads, Windows 10 runtime, Wine pipelines | n/a | Partly | None for the fps without frame generation (DLSS Balanced would lower card time, but is a picture choice) | n/a |

### Open pull requests (not in a release; all by contributors, GPL-3.0 inbound)

| PR | Change | Their claim | Have? | Expected here | Risk |
|---|---|---|---|---|---|
| #83 (Grein) | Texture turns back off while they find nothing: a guarded texture hashed on its turn every 8th frame doubles its interval, up to 64, while turns find nothing | Texture refreshes 11-15 -> 3-5 ms a frame (all threads), turns 30 MB -> 4 MB a frame, 0 blind changes found; submitting thread 48-51 -> 41-44 ms at 45-55k list calls (runs differ by up to 3 ms) | No. **Ported** (`VICTORY_TEXTURE_TURN_MAX`, off) | 2-5 ms of the submitting thread where many guarded textures are in view (indoors and city) | Low-medium: a texture written only through another view is caught up to 64 frames late once quiet |
| #89 (Grein) | Preludes (state transitions, twin copies, prelude uploads) recorded on a thread of their own | Submitting thread ~2 ms less (23 of 26 pairs), frame median ~1 ms less | No. **Ported** (`VICTORY_PRELUDE_AWAY`, off) | 1-3 ms of the submitting thread (226 preludes a frame there, 16 us each in the driver) | Medium: recording order kept on one thread; the lists wait for it before they are sent |
| #93 (Grein) | The `victory-ask` thread at the highest priority | With `VICTORY_ASK_FIRST`: queued 2.5 -> 0.3 ms, the submitting thread's wait 5.9 -> 3.1 ms, frame median ~1.3 ms less | No. **Ported** (`VICTORY_ASK_PRIORITY`, off) | 1-3 ms, only with `VICTORY_ASK_FIRST=1` | Low |
| #109 (Grein) | `guard_ahead` beside the asking | Submitting thread ~0.9 ms less | No (needs #80) | Small | Medium |
| #108 (zzzz-26) | Idle snapshot buffers let go; write ranges kept sorted | Micro-benchmarks only (no frame claim) | No | Unknown; memory | Medium |
| #97-#99, #87, #88, #104, #70 | Warm-up, reports, decoding, an EXEC guard | Tooling / correctness | Not checked | None for fps | n/a |
| #40 (Dastano) | Opt-in DXR 1.1 RayQuery | Ray tracing | We have native DXR | n/a | n/a |

## Ported on branch `foxhound-port`

All off by default; each A/B-able in one run in release builds made with `--features ab`
(`VICTORY_AB=<seconds>,<switch>[,..]`) except the translator bit:

- `VICTORY_TEXTURE_TURN_MAX=<frames>` (`crates/victory-gpu/src/texture.rs`, PR #83): 64 in
  foxhound; unset/8 as before. In an A/B phase with the switch on: 64 (or the value set).
- `VICTORY_PRELUDE_AWAY=1` (`crates/victory-gpu/src/host.rs`, PR #89): the prelude's driver
  work on `victory-prelude`; its list takes its place among the submission's lists at once, and
  the submission (or the sender under `VICTORY_SUBMIT_SPLIT`) waits for the recording before
  `ExecuteCommandLists`. Fitted to our preludes (allocator trim, detiles, aliasing barriers of
  placed render targets).
- `VICTORY_ASK_PRIORITY=<-2..2>` (`crates/victory-gpu/src/watch.rs`, PR #93): only with
  `VICTORY_ASK_FIRST=1`; an A/B phase with it on gives the highest (2).
- `VICTORY_FLOAT_LOOSE` bit 16 (`ZERO_SIGN`, `crates/victory-shader/src/emit/{mod,float}.rs`,
  after `03ab7396`): foxhound's `VICTORY_HOST_FLOAT` set is `VICTORY_FLOAT_LOOSE=23` here.
  Translation-time (shader cache key), so one run per value. Test
  `valu_tests::float_loose_zero_sign_gives_the_console_bits` checks bit equality on the card and
  WARP.
- The refresh helper count cached (`shadow::wide_threads`, `e659ba8c`): no switch.

What matters most for us, by the claims: #83 (the texture turns), because it takes bytes off
the refreshes that sit on the submitting thread, the side that limits us indoors, and its
claim was measured at the same list-call load; then `VICTORY_FLOAT_LOOSE=23` for the card side
outdoors.
