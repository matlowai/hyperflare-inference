# KVDeck / KVLink Experimental Fork Changes (`matlowai/hyperflare-inference`)

> **Status:** Active Experimental Engine Research Fork (Alpha / Unstable)
> **Upstream Base:** `NVIDIA/hyperflare-inference` through v0.7.6+ (`f8be69c0`)
> **Scope:** 97 files changed (about 41,000 added lines) across `helios/` and `selene/`
> **Upstream Policy:** This fork deliberately makes deep, invasive runtime and scheduler modifications to prototype virtual-memory KV composition and Project Chimera seams. It is **not** intended or ready to upstream to mainline Hyperflare until these interfaces stabilize.

---

## Summary of Major Additions vs. Upstream `NVIDIA/hyperflare-inference`

### 1. Composable Virtual-Memory KV Bricks (`KVB3` & `/v1/kv/*` Bus API)
- **Pure-Rust `KVB3` v3.0 parser/encoder & brick registry** (`helios/src/server/runtime/kvlink.rs`, `selene/src/composite.rs`):
  - `POST /v1/kv/extract` — extract page-aligned `.kvb` / `KVB3` bricks with deterministic `BpeValidPagePadder` (eliminating BPE-impossible pad sequences across all `1..64` remainders) and guaranteed `message_boundaries` snapshots.
  - `POST /v1/kv/register_kvb3` — register external pre-computed `KVB3` bricks directly into the runtime store.
  - `GET /v1/kv/bricks`, `POST /v1/kv/offload`, `POST /v1/kv/reload`, `POST /v1/kv/evict` — live brick inventory, host-RAM offload/reload, GDSF-aware eviction with protection for external `.kvb3` handles, and zero-leak snapshot aliasing (`O(pages)` unaliased page range reservation).
- **Stacked `(H_bus, tail)` prefix caching behind `kvlink_brick_ids`** — allows mounted KV bricks to remain resident across turns while caching trailing chat/tool suffixes cleanly.

### 2. Live Mid-Bus Mutations, CoW Patching & Mid-Decode Hotswap
- **Copy-on-Write (CoW) mid-bus brick patch, evict, and rewind (`rp.open`)** — edit or delete a mounted brick without re-prefilling untouched leading or trailing bricks (`0` leaked pages).
- **Live mid-decode shared-VRAM hotswap & `<think>` excision** — supports swapping/dropping views while preserving in-flight output channels, releasing superseded/abandoned views, and preserving `codec_fields`.
- **Multi-turn ChatML tail rendering (`render_kvlink_chat_tail` with Guard C)** and `pread` fallback for external memory tables.

### 3. Hybrid Attention + Recurrent State Composition (`GDN`, `Keystone-KVB`, `Lightning-5M`)
- **4-launch batched SM120 composer** and **Löwdin symmetric orthonormalization (`sym_norm`)** + primer-aware `decay_blend` for multi-brick recurrent GDN state composition.
- **`Keystone-KVB`** structural anchor support and **`Lightning-5M`** sparse multi-million-token NoPE-stage / virtual-position composition path.
- **QSA raw ring invalidation** and dynamic `page_tokens` handling.

### 4. Additional Architecture Profiles
- **`Mistral5NoPeGdp` profile** (`NemoChonk-Nano` / Mistral-5 family): 32-layer GDP span discovery, 8192-element head plan, and shifted MTP clamp.
- **Arch #3 `Inkling 2 Mini` profile**: SM120 local-ring stitch kernel, dynamic `page_tokens`, and right-seam BPE padder.

### 5. Post-Load In-Place VRAM PEFT LoRA Patcher
- CLI flags `--lora-peft`, `--lora-scale`, and live HTTP endpoints `/v1/lora/status`, `/v1/lora/scale` for zero-restart in-place VRAM LoRA weight patching (without invalidating mounted KV bricks).

### 6. Reasoning-Loop Telemetry & Optional Governor
- **`LearnedMicroLoopPolicy`** (`helios/src/server/loop_policy.rs`, `loop_policy_weights.rs`, `runtime/loop_detector.rs`): embedded 1,345-parameter Stage-30 multi-language think-loop detector behind the `ReasoningLoopPolicy` seam, `H_top20` telemetry, and opt-in conditional Wait-fork / loop-breaker hooks.

### 7. Storage Hygiene & RAM-PLE Safety
- **SSD TBW write budget & `SSD=OFF` default** (`--prefix-cache-disk-max-write-gb-per-day 0`), state stripping + GDSF RAM eviction, and RAM-resident PLE execution paths to eliminate NVMe wear during high-throughput KVLink benchmarks.

### 8. Direct Neural Audio (`PlatoEar`) Project Chimera Continuous `audio_embeds_spans` Ingest Seam
- **Zero-Reexport, Zero-Extra-VRAM Continuous Audio-Embedding Injection** (`helios/src/model/prompt.rs`, `helios/src/scheduler.rs`, `helios/src/server/runtime.rs`, `helios/src/server/runtime/kvlink.rs`, `helios/src/server/protocol/`):
  - Reuses the existing `256 MiB` `VisionFeatureState.arena` (`external_image_slot_only`) so external BF16 continuous neural audio embeddings (e.g., `MOSS-Audio-8B -> Qwen4-35B-A3B` temporal projector) enter compiled `helios` prefill directly alongside mounted `.kvcore/` / `.kvb` bricks with **0 core re-export** and **0 MiB extra VRAM**.
  - Supports **simultaneous `.kvcore/` soul bricks + `audio_embeds_spans`** (`kvlink_brick_ids + kvlink_tail_only=true`) via `+consumed` offset shifting in `splice_kvlink_synthetic_prompt`, AND **`POST /v1/kv/extract` directly over raw spoken audio spans** (`22.45 ms`) via `PrefixHistory::append` conditioning preservation.
  - Strict fail-closed HTTP 400 validation (`bad_hidden_size`, `bad_dtype`, `truncated_bytes`, `nan_bf16`, `oob_start_idx`, `missing_shm_path`) and `0` leaked KV pages / bricks / image slots.

---

## How to compile KV bricks so that they do not hide each other (December 22, 2026)

The engine joins the bricks it is given. Whether the answers are right depends on **what stood in front of each brick when it was compiled**. No engine code changed for this; it is a rule for callers of `/v1/kv/extract`.

- **Do:** compile every new file behind the files that are already loaded. After an edit, compile the edited file behind the same front as before.
- **Do not:** compile every file behind the same opening text only. Then the bricks do not know each other, and one can hide another. An older note in KVDeck ("Law 10") recommended this. It is no longer the rule.
- **Pages:** the engine works in pages of 64 tokens. Keep each file at a whole number of pages, so that the front is read once and shared, not read again for every brick.
- **Known fault:** if files that stood in front are taken out, near-identical files can still answer facts, but may copy shared wording wrongly. Send such a file as plain text, or compile it again.
- **Parking:** `POST /v1/kv/offload` with `strip_state=true` drops the recurrent state. 16 % of the host memory stay free, at most 14 GiB, and 2 GiB below a cgroup limit. If the brick to be parked does not fit above that, the engine deletes other parked bricks to make room, or moves them back to their copy on disk if they have one, and the answer to the request does not name them. If there is still no room, the request is refused. So check `GET /v1/kv/bricks` after parking, and look at `flare_kvlink_ram_room_bytes` in `/metrics` before it.

Measured on December 22 on whole projects, with files swapped between host memory and GPU, real edits, thinking on, one run each, 120 questions per project:

| Project | This rule | Normal reading | Same opening only |
|---|---|---|---|
| Flask | 104 | 106 | 86 |
| image-to-3dlab | 120 | 120 | 90 |
| Django core | 106 | 106 | 82 |

These runs used a build from December 18. Flask was repeated the same day on `3cde48d7`: 105 with this rule, 106 with normal reading. The brick code has changed since (December 24 and 25, see below), and these three projects have not been run again on it. The story and all limits: [KVDeck journey](https://github.com/matlowai/KVDeck/tree/main/docs/journey).

---

## Live SM120 Blackwell Verification Receipts (Unified `main` Consolidation)

Verified live on a single RTX PRO 6000 Blackwell (`SM120`, `WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202`, `max_tokens = 262,144`, `SSD=OFF`, `0` leaked pages/bricks/image slots):

- **Unit Tests (`helios`):** `134/134` non-template Rust unit tests PASS across `audio_embeds`, `lightning_5m`, `lightning_lookahead`, and `server::protocol`.
- **8-Gate Core Qwen4 Parity Smoke:** `8/8` gates PASS (`1,472.5 tok/s` C8 RAM-PLE, `0` leaks, `0 B` SSD writes).
- **Direct Neural Audio (`PlatoEar`) `audio_embeds_spans` Probes 1–3:**
  - **Step-0 Text-Embedding Identity (`8/8` prompts):** `max |logprob_diff| = 0.00000000`, `max KL = 0.00000000`, `6/6` HTTP 400 fail-closed. *(Known rough edge: under `--mtp-draft-tokens 7`, `5/8` prompts stay bit-exact across 32 steps while `3/8` can exhibit minor DFlash2 MTP-7 draft drift after 6–31 bit-exact steps; `7/8` `100%` greedy match, `1/8` `96.88%` — `--mtp-draft-tokens 0` gives `8/8 = 0.00000000` KL across all `2,843` tokens.)*
  - **Sustained C8 Direct Neural Audio Decode (`n=8`):** **`1,177.34 tok/s`** (`6,074` tok in `5.16 s`, `Cutoffs = 0`), `8/8 (100%)` C3 vocal prosody parity vs PyTorch, Aligned WER `0.0942` (`F1 = 0.9157`) vs Shuffled `1.2474` / Slot-Zero `3.0019`, `.kvcore/` co-existence `HTTP 200`, audio-span `/v1/kv/extract` `HTTP 200` (`22.45 ms`).
- **5M Software-Context (`Lightning-5M`) Parity (Gate 9A–9C):**
  - **SM120 CUBIN Live:** `5,000,000`-tok FP8 NoPE Stage-1 Scan in **`7.47 ms`** (`857.28 GB/s`, `max_abs_diff = 1.91e-6`, bit-exact zero-mutation); `K=32` Virtual MRoPE Scatter in **`19.48 µs`** (`1,076.54 GB/s`, bit-exact).
  - **Compiled `kvlink_lightning_5m` (Rolling C8 `256k`):** `8/8 (100%)` needle recall, exact zero-overhead bypass (`0` alloc pages), fail-closed HTTP 400/403; real **`5,013,504`-token SWE-5M** blind MMU `4/4 (100%)` in `2.84 ms` + **`4/4 (100%)`** all-gold file & symbol hits with `enabled=true` (`Cutoffs = 0`).

- **A stored file no longer waits behind a long answer (December 24, 2026):** the closing token of a KV brick could wait 20 to 80 s while others were writing, because a larger, unused prefill graph with a far too small time estimate set the price of that step (`helios/src/scheduler/service.rs`). Taken from upstream 95002af7 (#1113), its first part. Live on one RTX PRO 6000, throughput policy, one long answer beside a series of files of mixed sizes: before 8 of 477 loads took 26 to 59 s, after 0 of 1,318 took more than 0.91 s; the stored files are the same. Writing speed: 1.4 % lower on average in three runs against three, while the old server varies by 7 % between its own runs, so neither shown nor ruled out.
- **A stored file takes about half the pages (December 25, 2026):** `/v1/kv/extract` also saved the state behind its closing token, which nothing reads and which is as large as the state of the brick. It is given back now (`helios/src/scheduler.rs`, `runtime/kvlink.rs`). One RTX PRO 6000, `Qwen4-35B-A3B`, 95 source files of about 1,400 tokens, one run each: 135 pages a file instead of 248; 40 of 40 questions about loaded files right with both servers; median time to the first token 0.257 s instead of 0.240 s. Large files gain less, because the text itself is not smaller. Storing the same file twice no longer keeps 171 pages for good.
- **Storing after ordinary reading (December 25, 2026):** a text that had been read as an ordinary prompt before could be refused by `/v1/kv/extract` until the cache was emptied. It is stored now.
- **A stored file has its place before it is read (December 25, 2026):** `/v1/kv/extract` could read a whole text and then refuse it ("published only X of Y tokens"), because no place for its state was left or the state was thrown out before it was fetched. The place is set aside at the start now and the state is kept until the file is stored. Without a place the request waits while other work runs; if nothing runs that could free one, it answers 503 `capacity_exhausted` before reading. Give bricks back with `/v1/kv/evict` or move them with `/v1/kv/offload`.
- **A stored file holds only its own pages (December 25, 2026):** a file that `/v1/kv/extract` stored behind others kept the whole text in front of it on the card for as long as it was stored, although joining and answering read only its own pages and its state. Files behind the same front shared it, but every other front was a full copy. After it is stored, the file now gets a checkpoint over its own pages alone (no page is copied, its state is copied once on the card), and the front becomes ordinary cache: the next file of the chain still starts from it, and it leaves, least used first, when room is needed. Then it is read again. `flare_kvlink_front_tokens_total{source="cache"|"read"}` counts the tokens of fronts that were found and that were read, `flare_kvlink_held_front_pages` the pages that stored files hold beyond their own (0, except where a card was too full to separate them). One RTX PRO 6000 with a limit of 80 GB, `Qwen4-35B-A3B`, 989 source files of one repository, stored in groups behind each other, a fifth of the front leaving after each question, one run each: 485 files (1.44 million tokens) before the first refusal instead of 217 (0.84 million). With fronts that change less: 475 instead of 304. Both numbers with the next change too. 34 of 34 answers are the same token for token as before, without drafting at temperature 0, also with the cache emptied while they are written, after a trip to host memory and for two files behind the same front.
- **What only looks taken gives way, and a refusal says what was short (December 25, 2026):** a state has no memory of its own, it lies over a fixed run of pages, and one page in use there takes the place away. So a card could refuse a file of one page with thousands of pages free. Now, when nothing is left that the cache can throw out, joined copies of old questions that nobody reads are given back, and the pages of stored files are moved out of the way of one state. A refusal of `/v1/kv/extract` names which of the two was short, with numbers. Files of one page each, same card, one run each: 760 before the first refusal, with 8 pages left, instead of 465 with 16,324 left; behind fronts of 100 pages: 759 instead of 320. That is almost every place for a state the card has (767). Both numbers with the change above.
- **Answers with a grammar go on after the reasoning (December 25, 2026):** since the merge of upstream 0.7.6 an answer with JSON output, a schema or strict tools could end with `length` right after its reasoning. Seen in a unit test with a thinking budget, not measured on a card.
- **Who holds the pages (December 25, 2026):** a file that was taken away stays in the cache with its state, and no number told that such states can be thrown out. On a card with 86,720 pages about 40,000 looked lost. None was: after emptying the cache every page was back. `flare_obtainable_kv_pages` (and `arena.obtainable_pages` in `/v1/kv/bricks`) now says what a new request can have: the free pages and all that the server throws out by itself, states included, each page once. `flare_kv_pages{holder="..."}` names every page and adds up to all of them; `unnamed` must be 0. The older numbers are as they were.
- **Host RAM under a limit (December 25, 2026):** bricks that move to host RAM respect the cgroup limits of the server (`memory.high` included), with 2 GiB to spare. `/metrics` tells the room that is left as `flare_kvlink_ram_room_bytes`; KVDeck reads it.
- **Limits that fit your computer (December 25, 2026):** the code carried habits of the computers it was written on.
  - Stored files moved to host memory only while 14 GiB stayed free there, too much for a computer with 32 GB. The reserve now fits the computer: 16 % of its memory, at most 14 GiB, the rule of KVDeck. `--kvlink-ram-reserve SIZE` sets another.
  - Bricks could move to a disk only below one folder of the computer it was written on, and a request could name any folder there. The folder is now set at the start (`--kvlink-nvme-offload-dir`, without a value `~/.cache/flare/kvlink-bricks`; still off when the option is not given). `nvme_dir` in a request must be that folder or one below it; `..` and symbolic links below it are refused.
  - The daily write cap of 20 GiB for these bricks follows `--prefix-cache-disk-max-write-gb-per-day` also on a server without a prefix store.
  - `RAYON_NUM_THREADS` above 8 is respected for LoRA patches and orthonormal states; before, 8 was the most.
  - More than 16 requests at once keep one joined view each; before, 16 was the most, and further ones were joined again.
  - Tests that need our model, adapter or recordings name them by `FLARE_KVLINK_TEST_*` and are skipped elsewhere.
- **Which build is it (December 25, 2026):** `flare --version` names this fork, the commit and its time (UTC); a server says the same in `/metrics` as `flare_build_info{version,fork,commit,commit_time}`. Without the Git folder both say `unknown`, unless `FLARE_BUILD_COMMIT` and `FLARE_BUILD_COMMIT_TIME` are set for the build.
- **The text in front of stored files stays longer (December 26, 2026):** a file stored behind others starts from the state behind the file in front of it. In the middle of such a chain the cache took that state for free to drop, so on a full card it left before old questions that nobody asked again, and after a change the text in front was read again. It now costs what reading that file's own text costs, half of it in the middle of a chain, and loses that price when the file is taken away. One RTX PRO 6000 Max-Q, `Qwen4-35B-A3B`, a card that is full, one person with two projects of 120,000 tokens, 13 edits a run, together with the next entry: middle first word after an edit 1.30 s (one run) instead of 2.41 and 2.53 s; read in all 1.32 instead of 1.93 and 2.00 million tokens. With eight such projects at once 38 % less text in front was read; half was wanted. With room to spare nothing changes.
- **A joined copy goes with its files (December 26, 2026):** `/v1/kv/mount` joins stored files into a copy with a name that can be guessed. The copy outlived its files, so a question with its name was still answered from a file that had been taken away. It goes with the first of its files that is taken away, stored anew or leaves the card, and the name is unknown then. It also costs only what joining costs, so it no longer pushes out text that is still wanted. A client that keeps such a copy by name hears "unknown" sooner than before.
- **Joining files waits for room, and the server says how much there is (December 26, 2026):** a question with `kvlink_brick_ids` has its files joined before it enters the queue, and that step answered 503 at once when no pages were left, although every other request waits. With `kvlink_wait_seconds` in the request (`wait_seconds` in `/v1/kv/mount`) the joining waits that long at most: until pages are back, an answer has ended or a copy was given back. It is refused earlier when nothing runs, nothing is on its way and every joined copy that somebody holds belongs to a question that waits itself. Without the field a joining is answered at once, as before. The server sets no upper limit, the end of the connection is one; a negative number is a 400. A joining that fits passes others that wait. It throws text out of the cache only if copy and state fit then, and gets at once what a joining without the field gets: text in front of stored files is let go if that is enough, and pages are moved once to make a place for the state. One that needs more than the whole card is refused at once. Answers that were set aside for want of pages have their pages reserved. A request to sleep waits for these joinings as for every other request.
- **`room_pages`, and a changed meaning of `obtainable_pages` (December 26, 2026):** `arena.room_pages` in `/v1/kv/bricks` is the number of pages that can be had at that moment, with those on their way back, joined copies that nobody reads and places kept for running requests that were not promised. `obtainable_pages` and `flare_obtainable_kv_pages` say the same now and are therefore higher than before; they left those three out. Not in the number: text in front of a stored file where the card was too full to separate the two (`flare_kvlink_held_front_pages`). `flare_kvlink_join_waits_total{end}` and `flare_kvlink_join_longest_wait_seconds{end}` count the joinings with a time to wait, by their end: `joined`, `refused` (no room), `failed` (another error, such as a file that is not there any more) and `gone` (the caller left).
- **A question that cannot be read any more is refused and does not wait for ever (December 26, 2026). This changes what every client sees:** when stored files hold the pages, nobody else is answered and a question that has not begun finds no room for its own text, its stream used to stay open without a word. Now it ends with the error `capacity_exhausted`, which says what was short and what to do: give bricks back (`/v1/kv/evict`), move them to host memory (`/v1/kv/offload`), or send a shorter question. If questions keep room from each other with their joined copies, one is refused and the others wait for its copy. An answer that has begun is never ended by this. A question whose cached beginning takes more room than it saves is read without it, also when stored files are on the card.

---

## Planned / Upcoming Experimental Seams
- **Universal Multi-Layer DeepStack + DSP Audio Seam Polishing:** Tightening MTP-7 draft determinism on high-entropy audio-conditioned tokens and streaming `80 ms` WebSocket audio-frame ingestion into `KVDeck Studio`.

---

## Attribution & License
All modifications in this fork are released under the same [Apache 2.0](LICENSE) terms as upstream `NVIDIA/hyperflare-inference`. See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream and third-party attributions.
