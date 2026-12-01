# How the console's CPU and GPU share memory, and how a PC should do it

Design for the frame-rate work after T7.1 (2026-11-29). Goal: 30 frames a second or more without
frame generation on an RTX 5080 / Ryzen 7 9800X3D, with the picture as it is now. Written from our
own code, logs and measurements (runs 55-67); no text or code from the GDK.

## 1. The console

The Series X has one pool of memory (16 GB, of which the title gets about 13.5) that the CPU and
the GPU both read and write. There is nothing to copy between them:

- **One address for both.** A buffer the title fills on the CPU is read by the GPU at the same
  address, the moment the command list that names it runs. A command list is a list of addresses.
- **The title says how each processor reaches its memory.** Each allocation carries attributes:
  ordinary cached memory (the CPU reads and writes it freely), *write-combined* memory (the CPU
  writes it and does not read it back: constants, vertex streams, upload rings), and memory meant
  for the GPU alone (render targets, GPU-written buffers).
- **Synchronisation is the title's own.** The title knows when the GPU is done with something (fences
  and memory values it waits for) and only then reads what the GPU wrote, or writes over what it
  read.

So on the console a frame costs the title its own CPU work and the GPU its own GPU work, and the two
overlap.

## 2. What the layer does on a PC now

A PC has two memories: the CPU's (64 GB here) and the card's (16 GB), joined by PCIe. A GPU program
cannot read the title's memory where the title wrote it, at least not quickly. So the layer keeps
**host copies** of title memory and brings them up to date before each submission:

| Step | What happens | Cost a frame (release, run 63, ~6,000 draws) |
|---|---|---|
| Find what changed | Windows' write watch over title memory (`watch::kernel_written`), plus read-only guard pages on hot blocks | write-watch 3.8 ms |
| Refresh host copies | ~7,000 refresh items a frame, ~6,000 of which turn out unchanged; the rest copied CPU-side | refreshes 9.7 ms |
| Copies on the card | ~3,700 copies of big title buffers kept in card memory, compared and brought up to date there | 7.9 ms |
| Copies and fills | the title's own copy and fill commands done on the CPU | 3.8 ms |
| Planning card steps, heaps' records | what each submission does on the card and when | ~4 ms |
| Copy back | what shaders wrote, copied back to title memory where the CPU may read it | 3.5-4 MB a frame |
| Sending, present | the driver calls themselves | ~4 ms |

All of this sits on one thread, the submitting thread, at about 40-45 ms a frame. That thread is the
frame rate: the card draws only 93-111 W of ~360 W (run 67), and running a frame further ahead feeds
the card without making frames faster (run 67). Moving the thread's own waits elsewhere changes
nothing (run 66). Memory: about 5 GB of host copies of title memory, and Windows backs every byte of
card memory with PC memory (run 56).

**What does not work:** reading title memory where it lies over PCIe for everything (renderer port 1,
`VICTORY_PORT_CONSTANTS`): 3.7 fps (run 62). The card reads the same data many times a frame, and
each read crosses the bus.

## 3. The idea: place each kind of memory where its use says, and stop checking what cannot change

The console title already tells us how it uses each allocation (section 1). The layer records it
(`xmem::note_protection`, `shadow::title_memory_write_combined`) but uses it only to skip copy-back
(`VICTORY_WC_NO_BACK`). This design uses it to decide where memory lives, so that most of it never
needs a per-frame check or copy.

| Class | How the title marks or uses it | Where it lives on the PC | Per-frame work |
|---|---|---|---|
| **A. CPU-written, GPU-read** | write-combined (`0x400`); ~4.5 GB in this title (2,259 MB + 2,199 MB, runs 63-64 logs) | **the title's memory is card memory the CPU maps** (resizable BAR, `D3D12_HEAP_TYPE_GPU_UPLOAD`): the title's CPU writes go straight to the card | **none**: no watch, no refresh, no copy, nothing sent |
| **B. Rarely written, read a lot by the GPU** | geometry, textures, static buffers: written at load or by streaming | host copy in card memory, as now | none until an event says it changed (a guard fault, a page mapping, a DirectStorage write, the title's own copy command) |
| **C. GPU-written, CPU-read** | ordinary cached memory that shaders write (read-backs, queries, readable results) | card memory, copied back | copy back only the ranges the title's CPU then touches (read guard), when it touches them |
| **D. CPU-read-write, also GPU-read** | ordinary cached memory | host copy, as now | the write watch and refreshes, as now, but over this class alone |

Today every class is handled as D. If A and B leave the per-frame path, the write watch, the
refreshes and the copies on the card shrink to class D's share.

### Class A in detail

- When the title allocates write-combined memory and does not ask for a fixed address, the HLE
  (`xmem`) returns the CPU mapping of a `GPU_UPLOAD` heap instead of PC memory. The title writes
  there as it would on the console. Writes cross PCIe as write-combined writes, which is how the
  console's CPU writes such memory too.
- The GPU side registers the range as **placed**: a shader's address in it resolves to the heap's
  own GPU address plus the offset (`shadow::lookup` already maps title addresses to host buffers).
  No host copy, no watch, no refresh.
- What shaders write there stays there (`VICTORY_WC_NO_BACK` already does this for copies).
- Where the title asks for a fixed address (or 32-bit addresses) and the heap's mapping cannot be put
  there, the range stays class D. The first measurement (phase 0) says how much that is.
- If the title's CPU *reads* class A memory, the read crosses PCIe uncached: very slow. The console
  forbids nothing here, but a title that marks memory write-combined does not read it on the console
  either, as such reads are slow there too. Phase 1 counts such reads (a guard or a sampled check)
  before anything is relied on.
- `VICTORY_WC_BAR` is the half-step already in the code: write-combined buffers get a host copy in
  card memory the CPU maps, but the title's writes still go to PC memory and are refreshed into it.
  Class A removes that refresh.

### Class B in detail

The write watch costs mostly the pages it walks (mgrein's measurement: 0.8 ms per GB walked,
three times that with other threads busy). Memory that changes only on events need not be walked:
it is guarded (made read-only after its copy is taken), and a write fault, a page-mapping call, a
DirectStorage completion or the title's own copy command marks it stale. The guards already exist
(`watch::guards`, `VICTORY_GUARD_HOT`); what changes is that these ranges leave the per-submission
write-watch asking entirely.

### Class C in detail

Today a submission whose lists read title memory that a flight may write waits for that flight
(`relay_wait`, run 64: 6.3 % of the submitting thread). Copy-back and the waits are kept only where
the title's CPU reads the memory: cached memory, with a read guard that triggers the copy-back on
first touch.

## 4. Phases, each measured before the next

Each phase ships behind a switch, defaults off until an in-run A/B (`VICTORY_AB`, same scene, phases
of 10 s) shows a gain and the picture is unchanged (captures, black and white shares).

| Phase | Work | Measured by | Expected |
|---|---|---|---|
| **0. Census** | For each title allocation: attributes, size, fixed address or not; per frame, refresh items, bytes refreshed, write-watch pages walked and card copies, by class. Diagnostics only | a log line every 5 s | how much of the 40-45 ms each class carries; whether A and B are big enough to be worth it |
| **1. Class A behind `VICTORY_WC_DIRECT`** | `xmem` backs non-fixed write-combined allocations with `GPU_UPLOAD` heap memory; `shadow` registers them as placed; a guard counts CPU reads of them | in-run A/B; captures | the write watch, refreshes and card copies for class A gone (if A carries half the refresh work: ~10 ms a frame) |
| **2. Class B behind `VICTORY_EVENT_STALE`** | big rarely-written ranges leave the per-submission write watch; guard faults and the title's map, copy and DirectStorage events mark them stale | in-run A/B; captures; texture lateness | write-watch walk down to class D's pages (~3 of 3.8 ms) |
| **3. Class C behind `VICTORY_READ_BACK_LAZY`** | copy-back and relay waits only for cached memory, triggered by a read guard | in-run A/B; captures | most of `relay_wait` (~2-3 ms) |
| **4. The submitting thread's rest** | with less to do, the planning and the parallel refresh fan-outs shrink; profile again (WPR + `samply`, scratchpad `profsum.py`) | profile and A/B | whatever is left over 33 ms |

A rough budget: 40-45 ms now. Phase 1 might take 8-12 ms, phase 2 about 3, phase 3 2-3: about 28-32
ms, around 30 fps in the scenes tested, more in light ones. Each figure is a guess until phase 0's
census replaces it.

## 5. Risks

- **The title reads write-combined memory after all.** Then class A reads cross PCIe uncached
  (microseconds each). Phase 1's read guard finds them; such ranges go back to class D.
- **Card memory.** Class A moves up to ~4.5 GB of title memory onto the card, where textures also
  live (12-13 GB line on this card). The texture queue's room test must count it.
- **Commit.** Card memory is backed by PC memory too (run 56); the pagefile is now 32-64 GB.
- **Addresses.** Fixed-address and 32-bit allocations stay in class D.
- **Resizable BAR** must be on (it is here: `GPU_UPLOAD` heaps are in use for card copies).
- **The picture.** Each phase is checked against captures before it becomes a default.

## 6. Where to start

Phase 0, in diagnostics builds: `xmem::note_protection` already sees each allocation with its
attributes; `shadow` and `watch` see every refresh and asking. A census that joins the two by address
range answers the first question: how much of the frame's 40-45 ms is class A and B memory.

## 7. Phase 0 results and the first phase 1 try (2026-11-29, runs 68-69)

**Census** (`crate::census`, diagnostics builds; per frame in the world, ~6,000 draws):

| | write-combined (3 ranges, 4,458 MB, all at our addresses) | cached (11 ranges, 57,978 MB, mostly reservations) |
|---|---|---|
| refresh checks | 5,700-5,800 (85 % nothing new) | 1,600-1,800 |
| refreshes that copied | 800-900, 13-14 MB, ~4 ms of helper time | 170-210, 32-41 MB, 17-29 ms of helper time |
| write watch walked | ~1.5 GB: all of it (~3.9 ms in the kernel) | ~25 MB, and ~340 askings a frame refused (memory not write-watched) |
| to copies in the card's memory | ~10 MB | 20-27 MB |

Guards on top (all threads): ~13 ms waiting for them and ~15 ms changing protections a frame.

**Phase 1 in place** (`VICTORY_INPLACE=2`, new `VICTORY_INPLACE_WC=1`: only write-combined memory opened
as a heap in the PC's memory, the card reading it over PCIe): only windows qualified (60, 272 MB; no
title buffer), and the frame went to ~400 ms (2.7 fps; the picture unchanged). Reading title memory
from the PC's memory is too slow for the card whatever its class, as renderer port 1 showed (run 62).

**So class A must be in the card's memory.** D3D12 gives no way to make card memory the CPU maps
appear at an address the layer chooses (`GPU_UPLOAD` heaps are mapped where the driver puts them, and
`OpenExistingHeapFromAddress` takes the PC's memory only), so the title's own write-combined addresses
cannot be card memory. What remains for write-combined memory:

1. **Copies by the card's copy engine**: the CPU only finds what changed (write watch, as now); the
   bytes go from the title's memory, opened in place as a copy *source* only, to the copy in card memory
   by a copy queue (DMA over PCIe once per changed range, nothing read by shaders over the bus). That
   takes the copying (13 MB write-combined, 32-41 MB cached a frame) off the CPU's threads, but not the
   write watch.
2. **A cheaper finding of what changed** for write-combined memory: the title rewrites much of it every
   frame (constants, rings), so asking the kernel about 1.5 GB to learn that is mostly cost; ranges
   known to be rewritten each frame could be copied whole without asking.

Both need their own census first: how much of the write-combined memory is rewritten every frame.

**`VICTORY_WC_BAR` (run 70)**, the copy kept only in card memory the CPU writes: 6 ms less work a frame
on the submitting thread (refreshes, sends and compares of 3,359 write-combined buffers gone), but the
card was busy some 20 ms longer for the same scenes and the title waited for it: no faster frame. Card
memory the CPU can map is not as quick for the card to read as its own. The copy engine's form keeps the
copy in ordinary card memory and moves only the bytes, so it is the one left to try for class A.

## 8. What the console's documentation adds (GDKX 2026.04 docs, GDK 260400 headers) [GDK-informed]

Read for reference; summarised in our own words.

- **Who may reach memory is set when it is reserved.** An allocation's flags say whether the CPU alone
  (`XMEM_CPU`) or the graphics side too (`XMEM_GRAPHICS`, `XMEM_GRAPHICS_32BIT_ADDRESS`) reaches it; its
  protection carries the GPU's access (no access, read-only, read-write, execute, execute-read,
  execute-read-write) and whether the GPU sees CPU writes coherently. Physical pages mapped into a
  reservation later take the reservation's attributes: the mapping call carries none. The same pages
  can be mapped into a CPU-only reservation and a graphics one.
- **Graphics memory lies in the low 1,024 GB of addresses**, 32-bit graphics memory between 2 and 4
  GB. Card memory that D3D12 maps for the CPU lands wherever the driver puts it: it cannot stand in for
  the title's own addresses (section 7).
- **Memory the CPU caches and the GPU reads non-coherently must be flushed by the title** before the
  GPU reads it; the console's helper for that is inline code (a fence, a cache-line flush per 64 bytes,
  a fence). Such write-backs mark exactly what was written for the GPU. This title's own pool is
  cached and not coherent (protection `0x2004`), and it writes back with 8 short `clwb` loops (the
  earlier scan's "3 cache-line flushes" were call offsets, not instructions). Measured (run 78,
  `VICTORY_CLWB_SITES`): ~3,990 write-backs and 15 MB a frame, every frame, almost all from one loop
  and all over the 32-bit graphics heap's cached parts; 80 % of it lands on blocks guarded at that
  moment, since whole buffers are written back, not only what changed. None of it falls on the
  CPU-only view, so write-backs could replace the guards over the 32-bit heap's cached memory (a few
  hundred faults a frame) but not the CPU-only faults (~1,040). Used for real, the loop must be patched
  to a call: a trap per write-back costs ~4 ms a frame.

**Census by these attributes (runs 71-72):** CPU-only memory (3 ranges, 24.6 GB, mostly a reservation
for physical pages) has no refreshes and no copies, but takes ~990-1,120 write faults and 66-84 blocks
guarded a frame, the most of any class: its pages are also mapped into graphics memory, so writes
through the CPU-only view must still be caught. Cached memory takes ~640 more (or, with the 32-bit
graphics heap's parts told apart, ~250 there and ~30 elsewhere). Keeping hot blocks open longer
(`VICTORY_GUARD_HOT=250`) did not lower the CPU-only faults. The parts of the 32-bit graphics heap
come by a placeholder's replacement, whose protection was not noted before; mandy's GPU-read-only rule
(01d7f7f70) now covers them, and not reservations for physical pages, whose protection at reserving
says nothing of the pages mapped later (run 71: 470 GB of shader writes wrongly left out).
