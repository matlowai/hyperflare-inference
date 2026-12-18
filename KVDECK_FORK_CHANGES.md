# KVDeck / KVLink Experimental Fork Changes (`matlowai/hyperflare-inference`)

> **Status:** Active Experimental Engine Research Fork (Alpha / Unstable)
> **Upstream Base:** `NVIDIA/hyperflare-inference` through v0.7.6+ (`f8be69c0`)
> **Scope:** 69 files changed (`~37.9k` insertions) across `helios/` and `selene/`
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

---

## Planned / Upcoming Experimental Seams (Not Yet Landed)
- **Zero-ASR Project Chimera Continuous Audio-Embedding / Audio-KV Ingest Seam:** Allowing continuous neural audio embeddings (e.g., `MOSS-Audio-8B → Qwen4` temporal projector) to enter compiled `helios` prefill alongside mounted `.kvcore/` bricks with bit-exact `0.000000` text-only parity.

---

## Attribution & License
All modifications in this fork are released under the same [Apache 2.0](LICENSE) terms as upstream `NVIDIA/hyperflare-inference`. See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream and third-party attributions.
