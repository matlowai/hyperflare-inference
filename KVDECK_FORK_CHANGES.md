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
- **Copy-on-Write (CoW) mid-bus brick patch, evict, and rewind (`rp.open`)** — edit or delete a mounted brick without re-prefilling untouched leading or trailing bricks (`0` leaked pages). Bricks behind it keep what they had read of its old text. A patch needs a stored brick (`replacement_brick_id`) and gives a new joined copy, not a new stored brick.
- **Live mid-decode shared-VRAM hotswap & `<think>` excision** — supports swapping/dropping views while preserving in-flight output channels, releasing superseded/abandoned views, and preserving `codec_fields`.
- **Multi-turn ChatML tail rendering (`render_kvlink_chat_tail` with Guard C)** and `pread` fallback for external memory tables.

### 3. Hybrid Attention + Recurrent State Composition (`GDN`, `Keystone-KVB`, `Lightning-5M`)
- **4-launch batched SM120 composer** and **Löwdin symmetric orthonormalization (`sym_norm`)** + `decay_blend` for multi-brick recurrent GDN state composition. Joining for a question weighs the state of the opening text too, although the files behind it already contain it: at gamma 0.65 that is 27 % with three files and 3 % with eight. A primer-aware weighting that leaves it out is in the code, but this path does not use it. Read in the source; an effect on answers has not been measured.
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

- **Do:** compile every new file behind the files that are already loaded. After an edit, compile the edited file behind the same front as before. Bricks stored behind it still remember its old lines: send them as plain text until they are compiled again. Right after a change caught halfway, lists of which files hold the old or the new line were right 429 of 440 times that way, and 351 with the bricks as they were (KVDeck, December 26).
- **Do not:** compile every file behind the same opening text only. Then the bricks do not know each other, and one can hide another. An older note in KVDeck ("Law 10") recommended this. It is no longer the rule.
- **Pages:** the engine works in pages of 64 tokens. Keep each file at a whole number of pages, so that the front can be read once and shared. Whole pages make that possible, they do not promise it: when room is needed the cache drops a front, and then it is read again.
- **Known fault:** if files that stood in front are taken out, near-identical files can still answer facts, but may copy shared wording wrongly. Send such a file as plain text, or compile it again.
- **Parking:** `POST /v1/kv/offload` with `strip_state=true` drops the recurrent state. 16 % of the host memory stay free, at most 14 GiB, and 2 GiB below a cgroup limit. If the brick to be parked does not fit above that, the engine deletes other parked bricks to make room, or falls back to their copy on disk if they have one, and names them in the answer (`displaced`). Bricks that the same request names are never deleted for each other. If there is still no room, the brick is refused and stays on the card. Look at `flare_kvlink_ram_room_bytes` in `/metrics` before parking.

Measured on December 22 on whole projects, with files swapped between host memory and GPU, real edits, thinking on, one run each, 120 questions per project:

| Project | This rule | Normal reading | Same opening only |
|---|---|---|---|
| Flask | 104 | 106 | 86 |
| image-to-3dlab | 120 | 120 | 90 |
| Django core | 106 | 106 | 82 |

These runs used a build from December 18. Flask was repeated the same day on `3cde48d7`: 105 with this rule, 106 with normal reading. The brick code has changed since (December 24 and 25, see below), and these three projects have not been run again on it. The story and all limits: [KVDeck journey](https://github.com/matlowai/KVDeck/tree/main/docs/journey).

---

## Storing a file behind stored files: what a caller may rely on (December 27, 2026)

`POST /v1/kv/extract` with these fields beside `brick_id` and `body_text` or `body_tokens`:

| Field | Meaning |
|---|---|
| `behind_brick_ids` | The stored files in front, in their order. Empty or not sent: everything is as before. |
| `behind_compose_mode` | How their states are joined, with the names of `/v1/kv/mount`. Not sent: `decay_blend`. Send the mode with which questions about these files are asked. |
| `behind_gamma` | As `gamma` there. |

The first file must hold the opening of the chat if questions have one: `chat_prefix_system`, `primer_text` and `primer_tokens` cannot be sent beside `behind_brick_ids`, and neither can audio.

**Whether a server can do it.** Older servers overlook the field and store the file behind nothing. Send a request that stores nothing on any server: `{"brick_id": "x", "behind_brick_ids": ["x"]}`. One that knows the field answers 400 with `a brick cannot be stored behind itself`, an older one answers 400 with `kv/extract requires body_tokens or body_text`. The refusal of "behind itself" therefore comes before the missing text is looked at, and it stays that way. In a good answer `orig_pos_offset` is the number of tokens in front; 0 means that the field was not looked at.

**Errors, in the order in which they are looked for.** The first one is told.

| Status and code | When |
|---|---|
| 400 `invalid_request` | no `brick_id`; then: behind itself; then: the front said in two ways, or audio; then: `core_parameters` that the model does not have; then: no text; then: an unknown `behind_compose_mode` |
| 400 `invalid_request`, 409 `conflict` | for each file in front, in order: not stored (400), moved to host memory or disk (409, `/v1/kv/reload` first), stored with other `core_parameters` (400) |
| 409 `conflict` | the mode needs a state that the files do not have any more |
| 400 `context_length_exceeded` | the files in front are longer than the model reads |
| 503 `capacity_exhausted` | no room to join the files, or none for the new one, and nothing that runs will give any back |
| 400 `context_length_exceeded` | they and the new one are. This is looked at after the joining, so with a full card the 503 above can come first, and while something runs the storing can wait before it hears of it |
| 503 `server_unavailable` | the server goes to sleep |

**Room.** Files that stand in the joined copy where they stood when they were read are shared. A file that stands elsewhere is copied, so the copy can take as many pages as all the files in front, and one state. It is given back as soon as the last storing that reads behind it has ended; storings behind the same files at the same time share one. A copy that a question has read stays for the next question, as before. A storing that finds no room waits, like any other storing, as long as something runs that may give room back, without a limit of its own. `flare_kvlink_join_waits_total{end}` and `flare_kvlink_join_longest_wait_seconds{end}` count these joinings too.

**When the caller goes away.** While the storing waits for room, it ends and nothing is stored. In the queue it ends too if the copy was joined for it and nobody else reads it; if somebody reads it or a question has read it before, the file can still be stored. When its text is being read already, the file is stored. The copy is given back either way.

**What is stored.** A file like any other: it can be joined, stood behind, moved and taken away, and it holds its own pages and one state. But it is not the same as one that was read behind the text itself. Its text was read behind a state that is a mixture (`behind_compose_mode`), as a question about joined files is, and nearly every block of its pages and of its state differs from the other way of storing. So it is never used to put together a front, and text that is stored behind it as text later is read again from there on. Whoever stores a file this way should go on this way for the files behind it.

**What has been run.** One RTX PRO 6000 Blackwell, `WARMIND-Qwen4-35B-A3B-DUO`, December 27, 2026. Every build was one of that day and differed a little from this one, as said below.

*Seconds.* 131 files with 197,184 tokens, the server limited to 29.5 GiB with `--kv-cache-extend`, one or two tries each, files of 700 to 2,700 tokens:

| | Behind the text, as before | Behind stored files |
|---|---:|---:|
| all files there, front in the cache | 0.14 and 0.16 s | 0.25 and 0.26 s |
| all files there, front put together from them | 0.16 and 0.17 s | |
| 36 files in front missing, card with room | 7.65 s | 0.22 and 0.21 s |
| 36 files in front missing, card full | 120.0 s | 1.79 s |
| one file in front has moved, card full | 70.2 s | 1.01 and 3.29 s |
| one file in front has changed and is stored again, card full | 67.6 s | 2.42 and 2.45 s |

So it pays when something in front is missing or has changed; with the whole front there, storing behind the text is as quick. In the last two rows no token of the front was read again, against 135,040 and 137,728 before, and after each storing the server held one state for each file and none for a copy. These two ran with a build that also had a change which is not published. The rows above them ran before the copies were given back. Eight storings beside eight answers took 7.5 to 23.9 s on a server with 8 places, all of them taken by the answers.

*Right answers.* 8 real projects, six of about 130,000 and two of about 250,000 tokens, 43 to 59 stored pieces each, with the changes of 1, 5, 10 and 20 real commits; each changed file stored again, so pieces stand behind pieces that were stored this way, up to 35 deep (58 of the 384 questions ask about a piece 20 deep or more). 384 answers a way: 345 right behind stored files, 351 behind the text, 348 with the whole deck as text. The difference to the text is 1.6 points (from 5.2 fewer to 1.0 more, projects drawn again) and does not grow with the depth. Files that were stored behind the opening only, as a check that the questions see a loss: 71 of 96, against 90 with text. A loss of 5 points would be missed in about 1 of 4 such runs. This build did not give the copies back yet and weighed the joined states of 3 to 7 files in another way; these decks have more files.

Not covered: decks of few files, other models, several cards, a server without `--kv-cache-extend` on a card with little room.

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
- **A file can be stored behind files that are stored already, and only its own text is read (December 27, 2026):** a file is stored behind the text that stands in front of it. When a file in front had changed, was gone or was in host memory, all text behind that place was read again: 120 s for one small file behind 197,000 tokens on a full card. `/v1/kv/extract` now takes `behind_brick_ids`. The stored files are joined as for a question, and the new file is read behind that copy. What a caller may rely on is in the section below.
- **With `--kv-cache-extend` a front that left the cache is put together again from its files (December 27, 2026):** when a file is stored behind the text of others and that text is not in the cache any more, or only its beginning, the server takes the pages that those files hold and a copy of the state behind the last of them, in place of reading. It is the same bit for bit (one try each with two files and one of them a second time: 0 of 18,088 blocks of the state and 0 of 4,590 and 5,100 blocks of the pages differ). This needs every file of that text on the card or in its extension, in the same order and with the same text in front; behind the first one that is missing everything is read as before. A chain of files also keeps one state a file and one more, not two a file. Without the option nothing changes.
- **Files come back from host memory about eight times as fast (December 27, 2026):** `/v1/kv/reload` copied every file once more into new memory before it went to the card, and gave that copy back afterwards. That took 78 % of the time (measured once, with 295 files). The file is lent now, not copied, and its host memory goes back to the system on a thread of its own; a request that asks for room there waits for that. `flare_kvlink_ram_room_bytes` in `/metrics` does not wait: for a moment after a large reload it can show less room than there is (183 MB for 24 ms after 16 files, one try). RTX PRO 6000 (PCIe 5.0 x16), `Qwen4-35B-A3B`, 40 files with their states, 4.83 GB, five times each: 0.40 s instead of 3.26 s. An answer that runs meanwhile still stands still, but for 0.40 s (0.40 to 0.43, three times) instead of 3.34 s (once). Files on the disk are read and written without a second copy: ten files back from the disk in 0.98 s instead of 1.87 s, there in 1.71 s instead of 2.41 s (three times each, with a wide spread). `/v1/kv/offload` to host memory is as fast as before. The files on the disk have the same form, byte for byte. A file that cannot be written whole, because the disk is full, no longer leaves its beginning there.
- **Files that are moved to host memory no longer vanish without a word (December 27, 2026). This changes answers that clients see:** when host memory ran short, `/v1/kv/offload` deleted other parked files, also those that the same request had moved a moment before, and called them all moved. In a trial with room for 15 of 18 files the answer said 18, and 4 were gone. Now files of the same request never push each other out. What finds no room stays on the card with the status `refused` in `results`, and the others go. Files that the request did not name can still have to leave; the answer lists them in the new field `displaced` as `{"brick_id", "deleted"}`: `deleted: true` is gone and has to be stored again, `false` still lies on the disk. New is also that a request with several files answers 200 when only some of them could go (host memory, daily limit of the disk, disk full); it ended with an error in the middle before. If none can go, the request ends with the same status and `error` as before, and beside `error` stand `results` and `displaced`. `/v1/kv/register_kvb3` has `displaced` too; a file that cannot be entered displaces no other. The server writes one line to its log.
- **`/v1/kv/reload` says of every file where it is (December 27, 2026):** an unknown name or a full card ended the request in the middle, and nobody learned which files were on the card by then. All files are tried now. The status and the `error` are as before if one of them is not on the card at the end; beside `error` the body now has the fields of a good answer and the new `results` with `brick_id`, `status` (`ok`, `skipped`: was there already, `unknown`, `refused`, `error`), `tier` (where it lies now, `null` if unknown) and `reason`. In both requests `refused` means that the file can go later: there was no room, or the daily limit of the disk is reached. `error` is everything else, such as a broken file, one from another model or a full disk. A file on the disk is read only if the card has room for it.

- **Four tests that fail at times, not because of the changes of December 27, 2026:** the first two pass alone (40 of 40 each). All are left as they are. `unix_lane_fixed_files_and_mid_window_panic_drain_and_poison` insists on the fast way of reading files (`io_uring` with registered buffers). That needs locked memory, which all programs of one user share under one limit (`ulimit -l`, often 8 MiB). When other tests hold it, the reader falls back to ordinary reads, as it should, and the test fails. With a limit of 256 KiB it fails always, with 24 copies side by side in 24 of 120. `prefault_worker_spawn_failure_releases_fixed_vmas_for_retry` asks for a free range of addresses, gives it back and expects it to be free a moment later. Any other thread may have taken it by then. This cause is read from the source, not shown by a run. `reserve_mapped_host_vmas_claims_fixed_va_before_finalize` does the same and failed with "host address collision": in 2 of 7 runs of all tests, and in 2 of 100 runs of small groups of tests in which nothing of these changes runs. With the source from before these changes it did not happen in 100 such runs. `private_anonymous_resident_plane_matches_memfd_bytes_without_descriptor` looks up its memory in `/proc/self/maps` by the address at which it begins and did not find it: in 1 of 7 runs of all tests, and in 1 of 40 runs of a small group with the source from before. The system joins neighbouring ranges into one line, which would explain it; that too is read, not shown.

---

## Planned / Upcoming Experimental Seams
- **Universal Multi-Layer DeepStack + DSP Audio Seam Polishing:** Tightening MTP-7 draft determinism on high-entropy audio-conditioned tokens and streaming `80 ms` WebSocket audio-frame ingestion into `KVDeck Studio`.

---

## Attribution & License
All modifications in this fork are released under the same [Apache 2.0](LICENSE) terms as upstream `NVIDIA/hyperflare-inference`. See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream and third-party attributions.
