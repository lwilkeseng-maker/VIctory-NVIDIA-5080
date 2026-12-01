# Fork survey, 2026-11-30: what other Victory lines do for the frame

Goal measured against: 30 fps without frame generation on an RTX 5080 16 GB and
a Ryzen 7 9800X3D. Our state (HANDOFF T7.12, runs 121-126): in the city the
submitting thread works 45-90 ms a frame (refreshes of host copies 11-17 ms,
sends to card copies 7-20 ms and 46-55 MB, write-watch asking ~4 ms, heap
records, waits) and the card's lists take 43-49 ms. Both have to fall under
33 ms for 30 fps; no single change below claims that on its own.

Everything here was read, not built or run. All sources are GPL-3.0 (their
LICENSE files; GitHub reports GPL-3.0 for every fork named), the same as this
tree.

## Where we looked

- Configured remotes, fetched read-only: `lloyd` (VIctory-Linux, active),
  `rubenpannen` (VIctory-RTX5070: `VICTORY_ONE_POOL` experiments, unmeasured),
  `itsmk1` (input only), `mgrein` (nothing new since 11-27), `trustno1` (main
  still `41adb551`, already merged here). `avatarmanz`, `check6960` and `mimi`
  are gone from GitHub (404); their local refs end on 11-26/27 and hold
  renderer-port and RT work already superseded.
- `trustno1-coder/VIctory-NVIDIA`'s 3,029 forks: 2,295 pushed since 11-28 were
  compared with its `main` through the API; 147 are 3 or more commits ahead.
  Search of GitHub is refused for this account, so lines that are not forks of
  it were taken from what the forks credit: Biskwit/VIctory-reloaded,
  ProjectLeonida/mandy, Marvisak/VIctory, readmet3xt-lab/foxhound.
- The upstream's open pull requests (1,500 listed): most fork work of
  11-29/30 is there, with the author's measurement. 33 PR heads were fetched
  into `refs/forkhunt/*` (local only) and diffed against `41adb551`.

## Ranked

Ranked by what it could do for our frame, not by the size of the claim.
"Have" means the code is in this tree.

| # | Fork / source | Change | Their claim (their hardware) | Have? | Expected here | Risk |
|---|---|---|---|---|---|---|
| 1 | KruIN689 (PR 3809), 465d6a0eac, OGShotz | Launcher defaults: `VICTORY_LAZY_COMPARE_MB=64` + `VICTORY_LAZY_NARROW=1`, `VICTORY_TABLE_SAME=1`, `VICTORY_SUBMIT_SPLIT=1` | 30.9/30.1 -> 36.4/34.2 fps, frames over 50 ms 29/44 -> 2/25 per 1,000 (RTX 5080 + 9950X3D, native 1440p, Series X, no RT/DLSS). Lazy compare alone: submitting thread 74-79 -> 54-60 ms walking (3070 Ti + 5950X) | Yes, all off | The cheapest test with the largest CPU claim on our hardware class: several ms off the submitting thread. Lazy compare was never measured here | Low (env only). Lazy compare is read once (not A/B-able) |
| 2 | Biskwit/VIctory-reloaded | Title-memory windows in card memory the CPU writes through resizable BAR (`VICTORY_WINDOWS_BAR_MB=6144`) | Card busy 27-32 -> 18-21 ms (RTX 4090 + 12900K, Series S); with card buffers from 64 KiB, 43.8 -> 20.2 ms over three rounds | Yes, `0` on a 64 GB/16 GB PC (auto only on small hosts) | The one lever aimed at our card time: windows the card now reads from PC memory or gets by sends would be card memory, and their sends leave the submitting thread. Run 70's `VICTORY_WC_BAR` (buffers) was rejected; windows were never tried | Medium: 465d6a0eac saw the title crash in 2 of 3 runs with BAR windows (3070 Ti 8 GB); idle BAR windows are never let go (qlfu PR 3889 fixes that, not here); VRAM room |
| 3 | happyrain01 (PR 3650 sec. 9), tikD1337 (PR 3877) | The remapped-range queue compacted once in a while, not at every range once full | In-run A/B +4.2 % fps, p = 0.012 (RTX 3080); submitting thread 45.5 -> 40.5 ms, landing 27.5 -> 23.7 ms (4070 Ti SUPER + 7600) | **Ported** (`VICTORY_REMAP_SLACK`) | 2-5 ms of the submitting thread where the queue is full (outdoors, after minutes) | Low; A/B-able |
| 4 | remijn (PR 3726) | Sends taken into the submission's own memory only for copies a title buffer copy wrote lately; the others go up straight from their CPU sides | 21.1 -> 21.8 fps, preparing 35.1 -> 32.9 ms (RTX 3080, Series S); `VICTORY_SEND_OWN=0` (all direct) -4 ms | **Ported** (`VICTORY_SEND_OWN_COPIED`) | Most of our 46-55 MB a frame of sends stop being copied a second time on the CPU: a few ms of the send step | Medium: a byte the CPU rewrites while the card still reads it would arrive one submission late; A/B-able |
| 5 | happyrain01 (PR 3650 sec. 2, 6) | Refreshes, pending refreshes and the one write-watch asking on the exact runs draws read, not one min..max span per copy (`VICTORY_SPAN_ENVELOPE`); card copies filled by the card from title memory placed as a heap (`VICTORY_CARD_FROM_TITLE`) | 31.7 GB named / 9.55 GB checked a frame before; with items 2-6: preparing 52-80 -> 37-52 ms, CPU copies 29-52 -> 16-25 ms and 70-127 -> 50-70 MB (RTX 3080, not A/B'd) | No (our refreshes use the envelope: `front_spans_into`, `written_spans`) | The largest CPU claim aimed at our two biggest costs. Card-from-title needs section heaps, refused here ("Scattered") | High: ~1,000 lines through `Batch`; a run left out is a stale picture; not A/B'd by its author |
| 6 | nyxctura (PR 3896), stasadance (PR 3717) | The two particle light-atlas compute programs run as 32-lane local waves instead of folded wave64 (129 VGPRs folded spill past 255 registers) | Indoors 4-8 -> 26-31 fps; card p95 219 -> 27-61 ms (RTX 5070 + 7800X3D); happyrain01 saw that pass take up to ~50 ms of card time | Yes, as `VICTORY_WAVE_FOLDED_SKIP=lightAtlas` (off) | Large wherever many lights and particles meet (shops, interiors, maybe night streets); none in the daytime city | Low-medium: retranslates those two programs (shader key); the author argues the form is exact for them |
| 7 | victorportelada (PR 3705), happyrain01 (`VICTORY_LOCKFREE_NEW`) | The flush's sift without the dead per-flush snapshot of the asked ranges and without the journal's lock per copy | 14.6 -> 17.0 fps, refreshes 21.8 -> 16.3 ms (RTX 5060 + Ryzen 5 5600, replay) | No: `flush_all` still takes `ahead_snapshot_into` and never reads it | 0.5-3 ms of refreshes; smaller on 8 cores than on 6 | Low |
| 8 | remijn (PR 3499) | Shaders mark the 64 KiB pages they write; the card compare hashes only marked pages (`VICTORY_MARK_WRITES`, `VICTORY_WRITTEN_COMPARE=skip`) | 18.3 -> 20.0 fps, preparing 40.2 -> 38.8, GPU compare 3.3 -> 2.3 ms (RTX 3080) | No | 1-2 ms CPU and card | Medium-high: translator change, full retranslation; skip mode trusts the marks |
| 9 | purear (PR 3929, closed unmerged) | The submission's steps as one wide pass over all lists; small refreshes flushed in place; contiguous copies merged | Copies 12-16 -> 7.9-10.1 ms; light scenes 17 -> 25-35 fps, heavy scenes unchanged (RTX 3060 + 12700F) | No | Several ms in lighter scenes | High: 1,743 lines in the submission core |
| 10 | x86 (PR 3838) | Copy-back by memory class: GPU writes to classes the title's CPU does not read stay on the card (`VICTORY_UNIFIED_BACK`) | 31.3 -> 28.9 ms (RTX 5090 + 9950X3D, Series S, DLSS Performance) | No (we have `VICTORY_WC_NO_BACK` for one class) | Mostly the landing threads, off our critical path | Medium: picture where the title reads GPU results |

Also seen, smaller or already covered:

- Sumo1433 (PR 3102) `VICTORY_CBV_ROOT` + `VICTORY_CBV_CARD`: 132 -> 99 ms on an i5-10400F +
  RTX 4070 (the CPU's waits for the card 41 -> 3 ms). 10,900 lines with translator changes;
  OGShotz runs it on Turing. Worth a look only if our log shows long waits for the card.
- NICKNAMErutschovkonikovan (PR 3854) `VICTORY_PERF_NEXT`: split on by default plus AVX2 compare,
  18.0 -> 18.6 fps (RTX 5090 + 5800X3D); the AVX2 part is below noise in game.
- Rulemore (PR 3502): the idle-texture look 22.9 -> 1.8 ms: our `VICTORY_SWEEP_BESIDE` takes it
  off the submitting thread already (run 126).
- Colej1921 (PR 3951): spares released on a thread of their own, hitches 26 -> 4 seconds of 88;
  duckey-dev (PR 3850) `VICTORY_MAP_ONCE`: worst streaming frame 300-555 -> 170-210 ms. Hitches,
  not the mean frame.
- Biskwit's CPU items not in this tree: `VICTORY_PLACE_APART` (-2.3 ms), `VICTORY_UNDER_MASKS`
  (-1.65 ms), `VICTORY_CARD_NEAR` (-0.85), `VICTORY_PRESENT_OFF_LINE` (-0.8), `VICTORY_LAND_NOT`
  (-3.1, FSR 4's scratch only). A different line (Vice-Tay); each a port of its own.
- happyrain01 `VICTORY_SWEEP_AGE_PART` (+5.5 % A/B): the same walk `VICTORY_SWEEP_BESIDE` moved
  off the thread here.
- HQasper (PRs 3067, 3063): +57 % / +15 % with ray tracing, in the emulated ray query; our native
  DXR path does not run it.
- gurvancampion (RTX 5090, Linux): outdoor 8.6 -> 21.2 fps from guard waits and hole queries
  (23,670 -> 26 a frame): Wine's write watch, not Windows'.
- qlfu (PRs 3889, 3945): BAR windows let go when idle and sized by the card's tier; lock-free
  publishing in the write watch, refreshes 10.5 -> 9.45 ms (4070 Ti + 5700X). Pair 3889 with #2.

What the best-documented lines reach: Biskwit 28.8 fps on the Series S profile in the prologue
cell (RTX 4090), 21.1 fps on Series X there; QuasiForEver ~20-22 fps open world on an RTX 5080;
mandy 16-18 fps standing; KruIN689 30.9 -> 36 fps standing at a quiet spot on an RTX 5080 at
native 1440p without ray tracing. Nobody shows 30 fps in the open city on the Series X profile
without frame generation.

## Ported on branch `fork-hunt`

- `VICTORY_REMAP_SLACK=1` (`crates/victory-gpu/src/descriptor/host.rs`): the remapped-range
  history may grow to 1.5x its limit before it is compacted. Off: as before.
- `VICTORY_SEND_OWN_COPIED=1` (`crates/victory-gpu/src/host/send.rs`): long runs of copies no
  title buffer copy wrote in the last 8 frames go up straight from their CPU side; their pairs
  and every other copy as before. Title buffer copies, `CopyMemoryToMemoryX`, placed copies and
  the list's deferred writes are noted. A frame-rate line gives the MB sent straight. Off: as
  before.

Both are off by default and can be flipped in one run with `VICTORY_AB` (release builds with
`--features ab`).
