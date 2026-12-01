# How mature emulators keep CPU-written GPU data current, and what it means for Victory

Written 2026-11-30 for T7.12 (the city's submitting thread). Every guest below has one memory for
CPU and GPU, as the Series X has, and every host is a PC with a discrete card, as ours is. The
sources were read, not built or run; what follows is a summary in our own words, and no code was
taken from them. Read for this note (licence of each, as its own files say):

| Project | Files read | Licence |
|---|---|---|
| shadPS4 (`shadps4-emu/shadPS4` @ `8317cf44`) | `video_core/buffer_cache/{buffer_cache.cpp,.h, memory_tracker.h, region_manager.h, region_definitions.h, range_set.h, fault_manager.cpp}`, `video_core/page_manager.{cpp,h}` | GPL-2.0-or-later (each file's SPDX line) |
| Ryujinx (MIT; the maintained Ryubing line, read from the public mirror `eathtespagheti/ryujinx` @ `bc4d99a0`) | `Ryujinx.Memory/Tracking/{MemoryTracking, RegionHandle, MultiRegionHandle, SmartMultiRegionHandle, BitMap, ConcurrentBitmap, VirtualRegion}.cs`, `Ryujinx.Graphics.Gpu/Memory/{BufferCache, Buffer, BufferManager, BufferModifiedRangeList}.cs` | MIT |
| Xenia (`xenia-project/xenia` @ `95a5c3ee`) | `gpu/shared_memory.{h,cc}`, `gpu/d3d12/d3d12_shared_memory.cc` | BSD-3-Clause |
| yuzu's buffer cache (GPL-3.0-or-later lines) | not read: no public mirror was reachable; shadPS4's region manager descends from it and stands in for it here | - |

## 1. How each finds what the CPU wrote

| | Unit of tracking | How a write is caught | State kept |
|---|---|---|---|
| shadPS4 | the 4 KiB host page | page protection: a page the GPU's copy holds is write-protected; the first write faults (or, on Linux, a userfaultfd write-protect event) and the page becomes CPU-dirty and writable | per 16 MiB region two bitmaps of 4 KiB pages (CPU-dirty, GPU-dirty), 64 pages to a word, plus a summary word per region (which words have any bit set, which have any bit clear), so "is anything in this range dirty" is a few mask tests however long the range |
| Ryujinx | a handle per 4 KiB of each buffer over 4 KiB (one handle for small buffers) | page protection through the memory manager; the fault marks the handle dirty | a dirty bit per handle in a concurrent bitmap, plus a bitmap of handles already checked in this sequence (one sequence number per draw), so a handle is looked at once per draw however many bindings name it |
| Xenia | the 4 KiB page of the 512 MiB physical space | page protection with a watch callback that clears the page's valid bit | one bitmap of 4 KiB pages ("valid", and "valid and written by the GPU"), 64 to a word |
| Victory | the 64 KiB console page (`watch::PAGE`), the kernel's 4 KiB parts kept within it | write-watched memory: the kernel's write watch (`GetWriteWatch` with reset) over each asked range; view memory: read-only guards, one fault opening a 64 KiB block and every view of its pages | a journal of each page's last write (an asking number per page, lock-free mirror `WRITTEN_EPOCHS`), per copy the asking each page was last taken at (`Shadow::copied`), bits of blocks known clean (`PUBLISHED`) |

None of the three asks the operating system to walk memory to learn what changed: the cost of
tracking is paid per write (a fault, a bit), not per byte watched. Victory pays per byte watched for
write-watched memory (about 1 us a MiB walked, mgrein's figure, on top of 1.5-5 us a call) and per
write for views (a fault and a protection change a block, with every alias view of the page).

### Pages written again and again

Ryujinx counts, per handle, how often it was found dirty within a few checks of its last protection;
after five such times in a row the handle becomes *volatile*: it is no longer protected, and every
check treats it as dirty. That trades faults and protection changes for uploads of a range that is
nearly always dirty anyway. Victory has the same idea as `VICTORY_GUARD_REST` (on, 3 ms: a block a
fault opened stays open and counts as written at every asking for that long) and `VICTORY_GUARD_HOT`.

## 2. When each brings the GPU's copy up to date

All three upload **on use, for the range used**:

- shadPS4: when a draw or dispatch obtains a buffer (`ObtainBuffer` for the bound address and size),
  the CPU-dirty pages *of that range only* are gathered, their bits cleared (and their pages protected
  again), and uploaded. Small read-only buffers skip the cache altogether and are copied into a stream
  buffer each use.
- Ryujinx: at binding commit, each bound buffer range is synchronised (`SynchronizeMemory`): the
  multi-region handle calls back for each run of dirty handles inside the bound range, each handle
  reprotected as it is taken. Checked handles are remembered for the draw's sequence number.
- Xenia: before a draw, `RequestRange` for each range the draw reads (vertex fetch and the like;
  textures go through their own cache) walks the valid bitmap and uploads the invalid page runs
  inside that range.

Victory brings a copy up to date for every range a submission's lists *declare* (vertex and index
views, constant buffers in tables, root views, and every buffer view of the heap for shaders that
pick by index), merged per copy into the span that covers them all (`Batch::add`), once per
submission and again only after a step of ours writes title memory. Root views without a length run
to the copy's end. That is wider than "the range used", deliberately: shaders that read by address
are not told to us.

## 3. How uploads are batched

- shadPS4: one staging request per synchronised range for all its dirty runs, then one
  `vkCmdCopyBuffer` with a region per run (Vulkan takes many regions in one call).
- Ryujinx: dirty runs are uploaded as they are found (`SetData` into the backend's staging ring);
  adjacent dirty handles are joined into one run first.
- Xenia: runs of invalid pages, each copied with `memcpy` into a partial request from an upload
  buffer pool (a ring per submission), one `CopyBufferRegion` per run; the pages are marked valid
  (protected again) *before* the copy, so a write during the copy faults and is not lost.
- Victory: a refresh copies the stale pages of a copy into its CPU side (on several threads for long
  runs), marking what changed; at submission the changed ranges are taken out of the CPU sides into
  the submission's own upload memory (`host/send.rs`), runs of up to 256 bytes as (offset, value) pairs
  stored by one dispatch per copy, the rest one `CopyBufferRegion` each. With `VICTORY_TAKE_FINE` the
  written pages of copies in the card's memory are compared with the CPU side in 256-byte pieces and
  only the pieces that differ go up. Protecting before copying is the same order as Xenia's.

## 4. What the GPU writes, and reading it back

- shadPS4: GPU-written ranges get GPU-dirty bits; the page is read-protected only in its "precise"
  read-back mode; otherwise data is downloaded when the CPU's side is invalidated (a CPU write fault
  on a GPU-dirty page flushes it first) or at explicit sync points. A fault buffer filled by shaders
  tells which pages shaders touched.
- Ryujinx: each buffer keeps a list of GPU-modified ranges with the GPU sync number of their write
  (`BufferModifiedRangeList`). Uploads of CPU data skip those ranges (the GPU's bytes are newer). A
  read action is registered on the tracking handle: the first CPU access to such a range faults and
  flushes (downloads) just that range, waiting only for the sync number that wrote it. Buffers that
  are flushed often are given host-visible backing instead.
- Xenia: "valid and GPU-written" bits; resolves and memexport writes mark ranges; read-back to guest
  memory is on demand (and configurable), not after every submission.
- Victory: ranges shaders are declared to write are copied back to title memory after their flight
  (compare on the card, fetch the pieces that changed, merge by dword), except write-combined memory
  (`VICTORY_WC_NO_BACK`) and GPU-read-only memory; a refresh never takes title bytes over a range a
  flight may still be writing (`Shadow::pending`). The design note's class C (copy back on first CPU
  touch) is Ryujinx's read action.

## 5. What maps onto Victory, and what does not

| Idea | In Victory | Applies to the city's frame? |
|---|---|---|
| Fault-based tracking, cost per write | views (guards) | write-watched memory pays a walk per asking; faults per write over 1.5 GB of write-combined memory would cost the title's threads more (thousands of first writes a frame) |
| Summary bits so a clean range is one mask test | `PUBLISHED` bits, `WRITTEN_EPOCHS` (lock-free, a page at a time) | the ~9,000 refresh candidates a frame are sifted in ~2 ms; little left |
| Once per draw/sequence | once per submission, merged per copy | already |
| Volatile pages | `VICTORY_GUARD_REST`, `VICTORY_GUARD_HOT` | already |
| Upload only the range a draw uses | declared ranges merged per copy, root views to the copy's end | narrowing changes the bytes undeclared reads see: not byte-identical, so not taken |
| Dirty runs copied **once**, guest memory straight to staging | two passes and a scratch copy: title -> scratch -> compared with the CPU side -> CPU side, then CPU side -> upload memory | **yes**: see section 6 |
| GPU-written ranges excluded from uploads, flushed on CPU touch | pending ranges excluded; copy-back after each flight | class C of `docs/cpu-gpu-memory-design.md` |

## 6. What was brought in: `VICTORY_FINE_INPLACE` (off; A/B-able)

The emulators read each dirty byte of guest memory once on its way up. Victory's fine take
(`Shadow::take_fine`, `VICTORY_TAKE_FINE`) read a written block of the title's 174 MB graphics heap
twice and wrote it once more before the compare: the title's bytes were copied whole into a scratch
buffer (`copy_mapped`), and the scratch was then compared with the CPU side 256 bytes at a time, the
pieces that differ copied over out of the scratch.

With `VICTORY_FINE_INPLACE=1` (only with `VICTORY_TAKE_FINE=1`) the compare reads title memory where
it lies, 32 bytes at a time, each record once (`safecopy::changed`, the fault-safe routine the heaps'
records already use): a record that differs from the CPU side is stored over it and gets a bit; a
256-byte piece goes up if any of its eight records changed, and the pieces join into runs exactly as
before. Where a page of title memory cannot be read the routine stops at the fault; that piece of the
take is read as before (zeros for what is away), compared against the CPU side as it now stands, and
its changed pieces join those the records found. A piece over views the runtime keeps in its books
alone (`VICTORY_SOFT_VIEWS`, which the launcher sets to `copies`) is read as before. Proven
equivalent: the same CPU side, the same runs, so the card gets the same bytes
(`fine_inplace_runs_are_the_runs_before_byte_for_byte`: 600 cases of any start and length, a quarter
over reserved pages that fault; `fine_inplace_sends_the_same_runs`: two fine copies of every range
through the submissions' refreshes over write-watched memory, guarded views and views with blocks
away, landings included, the runs sent and both sides compared after every round).

Measured off the title (release, 9800X3D, other work on the machine):

| Benchmark | `VICTORY_TAKE_FINE` alone | with `VICTORY_FINE_INPLACE` |
|---|---|---|
| `fine_inplace_compare_speed`: 850 written 64 KiB blocks a frame, 4-16 KiB changed in each, one thread, out of cache | 4.11-4.57 ms a frame | 3.14-3.16 ms |
| `fine_inplace_city_frame`: a city frame's refreshes on the submitting thread (17 submissions of 3 flushes, ~9,000 refresh candidates, the 174 MB heap a copy in the card's memory, 50 blocks written before each submission) | 7.83-8.52 ms (median 7.74-8.35) | 6.93-7.57 ms (median 6.82-7.49) |
| the same, 100 blocks before each submission | 13.89 ms (median 13.42) | 11.90 ms (median 11.56) |
| `fine_heap_refreshes` (the heap alone, its long runs on the kept threads) | 3.59-3.93 ms | 3.44-3.53 ms |

Bytes sent are the same either way (8.8 MB a frame in 848 runs at 50 blocks). Expected in the city:
about 1 ms a frame of the submitting thread's refreshes (1-2 ms where the heap is written more),
and only with `VICTORY_TAKE_FINE=1`.

## 7. What is left, by the emulators' measure

The rest of the heap's cost is not the copy but the tracking: a fault on a title thread and a change
of protection on ours for every 64 KiB block written between two refreshes (`fine_heap_refreshes`:
4-5 ms a frame of the title's writes in faults), and for write-watched memory a kernel walk of every
asked range (~1.5 GB a frame in the city). The emulators avoid both by paying per first write of a
4 KiB page and keeping hot pages unprotected; Victory already keeps hot blocks open
(`VICTORY_GUARD_REST`, `VICTORY_GUARD_HOT`), and finer guards would mean more faults on the title's
threads. Uploading only what a draw binds (all three emulators) would need the reads Victory cannot
see (shaders that read by address) to be declared first; until then it would change what the card
reads, so it stays out.

## 8. Changing how writes are tracked (2026-11-30, branch `um-tracking`)

The city's submitting thread pays, a frame: ~5 ms of write-watch askings (~340 askings walking
~1.5 GB, the kernel taking them one at a time), ~13 ms of refreshes of which ~6,200 of ~7,400 checks
find nothing new, and the guards (~390 blocks made read-only, ~15.6 ms of a refresh thread's waiting
for their lock, ~19.5 ms of all threads changing protections). Asked: make the cost follow what the
title writes, not what is watched. What was done, and what was not and why:

**Done: `VICTORY_CHECK_GEN=1`** (off by default; `VICTORY_AB`-pickable). The refresh checks
(`nothing_new_single`, `nothing_new_with`, `nothing_new_all`) took two shared locks each (`OWNED`, and
the journal's for the standing asking's ranges): an interlocked change of a line every refreshing
thread reads, ~7,400 times a frame on seven threads, though the lists change ~17 times a frame. Each
list now has a number counted up under its write lock after every change (always, so the switch can
be flipped while the title runs); with the switch a thread keeps its own copy of each list with the
number it was copied at (under the read lock) and a check is one load of each number and a search of
its copy. The answers are the same (`check_gen_answers_as_the_locks_do`: 300 rounds of title writes,
askings begun and ended, memory owned and given back, the old and new answers compared at every check
and two model copies refreshed through each compared with title memory byte for byte;
`check_gen_copies_follow_every_change`). Measured (`check_gen_benchmark`, release, 9800X3D: 7,400 checks a frame in 17 submissions over a standing asking of 340 ranges, kept threads with a barrier per submission): one thread 0.18-0.19 ms a frame either way (~25 ns a check: the locks cost nothing uncontended); seven threads 0.92-0.93 ms a frame with the locks, 0.13-0.31 ms with the switch. So the checks themselves are at most ~1 ms of a frame, and the switch saves ~0.6-0.8 ms of it where seven threads check at once; the 13 ms of refreshes are the copies and askings of the ~1,200 checks that find something, not the checks.

**Not done: one asking per region per frame, its answer shared by the frame's submissions.** Not
correct for write-watched memory: what the title writes between one submission's asking and the next
(the constants the next submission's lists read) would not be seen by the next. The correct form needs
a cheaper proof that a block is clean, and only page protection gives one: cold blocks of write-watched
memory made read-only (as views' blocks are), so that the askings leave them out and only warm blocks
are walked. Two things stand in the way: `guard` serves only views (`is_view`: other memory is left to
the kernel), and a kernel write (`ReadFile`, DirectStorage) into read-only memory fails instead of
faulting, so every path by which the kernel writes write-watched memory would have to open it first
(`kernel_writing`). That is the next step, with a census of how many blocks stay clean for how many
submissions.

**Not done: volatile pages, Ryujinx's way.** An asking costs mostly the pages it finds written and
resets (~1.4 us each, a TLB shootdown), not the walk (~1 us a MiB). Leaving a hot part out of the
asking means splitting the asking around it (another call, 1.5-5 us) and noting it written at every
asking; to miss no write it must be noted whole, a 64 KiB copy of write-combined memory per refresh.
That gains only for runs of three or more hot 4 KiB parts; how many there are is a census to take
first (diagnostics: the parts the asking finds written, per page, over consecutive askings).

**Not done: re-protects off the critical path.** The guards say "clean" only of blocks that are
read-only; moving `VirtualProtect` out from under their lock needs a "being protected" state that the
fault handler accepts (a write between the protection and the note), in `open`, `open_unlocked` and
`settle`. Counting such a block written at every asking until it is protected, as asked, is what
`VICTORY_GUARD_REST` does already for blocks a fault opened.

## 9. Cold blocks of write-watched memory (2026-11-30, branch `fable-cpu`)

Section 8's next step, built and measured: `VICTORY_COLD_BLOCKS=1` (off by default;
`VICTORY_AB`-pickable), in `crates/victory-gpu/src/cold.rs`.

**What it does.** A 64 KiB block of write-watched memory that the askings found clean
`VICTORY_COLD_AFTER` times in a row (32 unless given, doubled for a block each time a write finds it
cold) is made read-only by the asking that would have found it clean once more, before that asking's
kernel call; if the call finds nothing written in it, it is cold. Askings leave cold blocks out (a
cold run at an end of the asked range is cut off, one of 1 MiB or more inside it cut out, a range
that is all cold costs no call and is answered from the journal, as published view memory is). The
first write faults into the guards' handler, which takes the block's state back before it gives
write access back; the kernel's write watch then keeps the write for the next asking.

**Why no write is missed.** One atomic state a block (open, cooling, cold, opening): only an asking
that holds the range cools, everything that opens takes the state first and changes the protection
second, so a write lands only in a block that is not cold. The kernel's writes are told ahead by the
paths that were already there for views (`kernel_writing`: `ReadFile`, `fread`, DirectStorage;
`writing`: our own copies back) and open the cold blocks there; nothing in a range the kernel is
writing is cooled. Memory freed, decommitted, committed anew, mapped over or protected by the title
(`title_memory_freed`, `title_memory_allocated`, `title_memory_remapped`, `title_memory_unmapping`,
the new `title_memory_changing` before a commit inside a reservation and before the title's own
`VirtualProtect`, which is bound to ours whenever the switch may come on) is forgotten first. A block
is cooled only if all sixteen of its pages are private, in memory and plainly read-write, and never
while the card reads title memory in place. One asking (and one answer from the journal) in 251 also
asks the kernel about what it would have left out: a write in a block that is still cold, or a cold
block the kernel no longer watches, is told as written, logged, and turns the switch off for the rest
of the run.

**Proven** (`cargo test -p victory-gpu cold::`): a copy refreshed through the askings is the memory
byte for byte after each of 1,500 rounds of stores, file reads told ahead, partial refreshes and the
switch flipped off and on (`a_copy_refreshed_past_cold_blocks_is_the_memory_byte_for_byte`); two
memories written alike, one asked with the switch and one without, name the same pages as new at
each of 1,200 askings (`askings_past_cold_blocks_tell_what_the_kernel_tells`); eight threads writing
and asking at once (`no_write_is_lost_between_askers_past_cold_blocks`); kernel reads, changes of the
memory, memory that is not plain, and the audit each have a test.

**Measured: it does not pay, as far as a model can say.** `cold_blocks_benchmark` (release, 9800X3D,
other work on the machine, a line good to ~0.5 ms): 340 askings a frame in 17 submissions, ~2,600
pages of 4 KiB found written a frame, six busy threads reading the memory: 2.6-4.1 ms a frame
without, 2.1-4.4 ms with 60-86 % of the blocks cold; the only layouts with a gain beyond the noise
are 1.5 GiB with the hot blocks gathered (2.61 -> 2.09, 3.54 -> 3.00). `asking_cost_by_part` says
why: under load a frame's askings are ~1.7 ms of walk (a microsecond a MiB), ~1 ms of calls (3
microseconds each) and 2.6-5 ms of forgetting the pages found written (1.0-1.9 microseconds a page,
the same as one asking a submission or twenty: each page's entry is changed and the other cores
told). Cold blocks take only from the first two, and pay for it with a fault (11-15 a frame in the
model) and a change of protection for every block they guessed wrong. Expected in the city: 0 to
~1.5 ms a frame of the submitting thread's 4.5-5 ms of asking, nothing of the refreshes' copies.

**The census** (`VICTORY_COLD_CENSUS=1`, any build, no protection changed): every five seconds, of
the blocks walked the share that had been clean for 2, 4, .. 128 askings, the writes a second that
ended such a run (each a fault with the switch on), the pages found written and the runs they lay
in (forgetting them costs by the run), and of those pages the share that lay in blocks written at
each of the 2, 4, .. 128 askings before, with the pages a block. The first
two say what the switch can leave out in the title; the last says whether the larger part can be had:
a block written before every asking need not be reset at all (asked without reset, its written pages
told every time, which they are anyway), which saves the 1-1.9 microseconds a page and the title's
own fault on its next write, at the price of a call of its own for each run of such blocks. That is
worth building only where the census shows runs of hot blocks with four or more pages each.
