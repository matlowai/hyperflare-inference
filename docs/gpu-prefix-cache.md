# GPU prefix cache

Helios retains immutable, content-addressed GPU checkpoints at exact consumed
token endpoints: complete message boundaries, the final prompt boundary, and the
terminal consumed boundary. Equal endpoints share one checkpoint through
parent-linked complete-page chains, ancestor pinning, and fenced retirement.
[Prefix-cache offload](prefix-cache-offload.md) extends this cache into host
RAM, local disk, and shared pool tiers; live output page growth and preemption
are specified in
[page growth, preemption, and readmission](scheduling-runtime-design.md#page-growth-preemption-and-readmission).
See [attention histories and cache policy](../helios/model-contract.md#attention-histories-and-cache-policy)
and [`PrefixCheckpointCache`](../helios/README.md#prefix-checkpoint-policy) for
the storage contract and Rust metadata API.

Distinguish three token classes:

- **Consumed tokens:** incorporated into every model state.
- **Pending token:** sampled but not yet consumed.
- **Visible output:** tokens exposed after presentation rules.

Only consumed history can define a checkpoint. Captured maintenance graphs
reset, restore, and snapshot declared continuation and partial-page state;
`helios/src/cache.rs` manages logical ownership, readiness, pinning, and
eviction without implementing model state-update math.

## Exact endpoint capture

The shared frontend renders the complete normalized conversation once. Annotated
Jinja templates emit zero-output byte marks, segmented templates record
completed segment counts, and native encoders record normalized-message byte
ends while appending output. Completed preambles and messages of every supported
role are eligible; the open assistant generation header is excluded.

Shared mapping converts those byte marks through the full prompt encoding's
untrimmed token offsets. An exact cut requires every preceding token to end at
or before the mark and every following token to start at or after it—BPE tokens
crossing a mark and overlapping Unicode spans never produce partial-token cuts.
Continuation truncation excludes later positions. Endpoints are sorted,
deduplicated, and strictly inside the prompt; image placeholder expansion shifts
them without splitting atomic image spans. Reuse depends on prepared prefix
identity, so context-dependent changes to earlier tokens cannot match an earlier
checkpoint.

The scheduler selects the last eligible complete-message boundary as the
candidate conversation anchor, or the prompt end when none exists. Zero snapshot
capacity suppresses all checkpoint cuts. When
`scheduler_checkpoint_extra_work_fraction > 0` (default `0.05`) and the prompt
opens a reasoning block (`output.content.start == OutputStart::Reasoning`), an
interior message boundary before the prompt end is kept as the conversation
anchor without charging its split so stripped reasoning tags do not break
multi-turn prefix reuse. Otherwise an interior message boundary is kept only
when splitting prefill adds predicted work within
`scheduler_checkpoint_extra_work_fraction` times estimated uncached prefill work
(exact zero split cost when the fraction is `0`), falling back to the prompt end
when it does not; retaining a budgeted interior anchor charges its split
overhead against that allowance while its single anchor snapshot copy remains
uncharged. Earlier complete-message boundaries compete in reverse message order,
followed by a distinct prompt end, with no capture-count cap or fixed
per-request snapshot share.

Extra captures share that request-local work allowance, charging the extra
predicted prefill time from splitting their enclosing interval plus
snapshot-copy time. Prefill and snapshot-copy estimates retain measured costs
after expiry. Unknown prefill or unmeasured snapshot-copy costs exclude prefill
extras without excluding the anchor: under a nonzero fraction unknown prefill
retains the last eligible interior message boundary as a best-effort anchor,
while under zero fraction it falls back to the prompt end. When the fraction is
positive and snapshot-copy cost is unmeasured, terminal capture permits at most
one in-flight discovery copy (priced at zero). Productive completed decode earns
the same fraction of measured decode time for a distinct terminal endpoint; a
coincident prompt and terminal endpoint uses one capture. Mandatory
conditioned-input state transfers do not charge this allowance, and preemption
preserves earned and spent allowance.

Snapshot rows come from the global allocator, which tracks physical KV-page
aliases. Selection checks a conservative feasible set of rows for future cuts
without reserving or evicting, and each immediate allocation minimizes extra
page backing within that set. Before arming an earlier extra, the scheduler
guards a row for the later anchor (revocable for mandatory request pages or
state transfers). Prefill destinations arm before their producing submission,
and distinct terminal destinations allocate after generation drains and before
the terminal snapshot submission; cancellation retains armed or copying
destinations through their last GPU-use fence. Extras without feasible storage
are excluded initially; if a selected extra later loses storage or its copy
estimate expires, prefill may retain the cut while omitting the copy (executed
splits stay charged; unsubmitted copies release work reservations).

At each required prefill endpoint, the scheduler drains submitted work,
snapshots live state, and publishes only after the copy fence completes, pinning
the shared parent and transferring completed private pages into the chain
without altering physical page order. Terminal capture uses the final consumed
count and excludes any pending token. Cuts stay exact token boundaries
independent of `page_tokens`, while prefix hashing uses fixed 64-token blocks.
Complete pages are immutable and shared; when `S % page_tokens != 0`, snapshot
storage owns the whole physical tail page and restore copies it into a private
allocation, while aligned maintenance never writes a shared full page.

The continuation state pool reserves row `0` for the null state. For runtime
concurrency `C` and maximum loaded verification width `W`, request slot `s` owns
rows `1 + s * W` through `1 + (s + 1) * W - 1`, and immutable snapshot `i`
occupies row `1 + C * W + i`, fixed while loaded. Metadata validation checks
source count, epoch, transfer direction, needed page mappings, and cross-row
aliases before state mutation. Snapshot and restore preserve committed state
without allocating during replay.

## Full prompt hits

Each checkpoint preserves the final hidden vector needed to project logits at
its exact consumed endpoint. On a full prompt hit, Helios restores the
checkpoint and runs the prepared resume-sampling graph instead of replaying an
already-consumed token or rerunning the prefix. Sampling state initializes from
the admitted request's parameters and seed; prefix reuse never inherits another
request's RNG stream.

## Branching and lifetime

A branch pins its ancestor checkpoint, shares immutable pages, restores state
into a private live slot, and allocates private suffix pages including any
required target or draft boundary pages. Duplicate publication releases only its
unused snapshot reservation without replacing the live request's page chain, and
admission reuse counts remain fixed as the request publishes additional shared
ancestors. Logical references and outstanding GPU use are tracked separately; a
page or snapshot slot becomes reusable only after both end.

GPU retention partitions eligible checkpoints into two tiers—probationary
(un-reused) before reuse-protected—ordered within each tier by `RetentionRank`
and checkpoint ID. `RetentionRank` orders by logical-request demand epoch, then
role (`Endpoint` < `Message` < `Anchor`), then consumed-token count, so demand
recency precedes role within a tier. Each admitted logical request receives a
demand epoch inherited by its captures. Fresh cross-request admission hits,
duplicate capture publications, and host-store restores with a live
fresh-admission waiter promote the selected checkpoint into the reuse-protected
tier. A published child inherits reuse protection only when its parent is
protected and covers at least one-third of the combined prefix
(`parent_len * 2 >= tail_tokens`), preserving linear multi-turn continuations
while keeping low-reuse scans behind a short boilerplate prefix probationary.

Retiring a ready leaf or compacted ready ancestor advances cumulative retired
ready pages and ready checkpoints. A protected checkpoint permanently demotes to
probationary (until a subsequent reuse hit) once elapsed retirements since its
last reuse hit reach full dual turnover—both `ready_tail_pages.max(1)` pages and
`ready_checkpoints.max(1)` checkpoints—or `2 * ready_checkpoints.max(1)`
checkpoints under snapshot-bound pressure. Reuse and promotion touch only the
selected checkpoint. Successful completion refreshes at most two checkpoints
(the published terminal and its direct parent from the cache record, local or
host-restored) with one completion-time epoch without promoting probationary
entries; grandparents retain their epochs. Without a terminal capture,
completion refreshes only the retained prefix. Cancellation after completed
inference (including client stops) refreshes only the retained prefix;
cancellation before inference and execution failure refresh nothing. Preemption
carries the admission epoch into readmission unchanged; duplicate publication
retains maximum role and epoch before retirement refresh.

Removable victims are unpinned leaves and single-child ancestors with no direct
request pin. Under page pressure (`need_pages > 0`), the allocator prefers
checkpoints releasing usable KV pages (leaf tail pages or snapshot-backing pages
unblocked by non-evictable owners) over blocked rows; ties preserve protection
tier, demand recency, and within the same tier and epoch prefer role-preserving
single-child compactions. When free KV pages suffice and only a non-conflicting
snapshot row is needed, normal tier and recency eviction runs so a snapshot row
reclaims without displacing hotter leaf pages.

Optional capture cannot displace an equal or higher `RetentionRank`. Optional
`Anchor` and `Message` captures reclaim lower-rank victims in
`(is_protected, RetentionRank, id)` order. Optional `Endpoint` captures
(prompt-end and ordinary terminal) use the same order while bounding cumulative
protected victim destruction by marginal token gain beyond the already-resident
parent (or full consumed length without one): role-preserving single-child
interior compactions (`child.role >= ancestor.role`, or any `Endpoint` interior
compaction) and older non-root `Endpoint` leaves cost zero protected budget,
while evicting higher-role (`Anchor`, `Message`) or root leaves—or compacting a
higher-role ancestor into a strictly lower-role child—charges the age-discounted
span `leaf_tokens / (1 + age)`, where `age = rank.use_epoch - victim.accessed`.
Early finish and preemption under page pressure use mandatory reclamation, which
can reclaim any eligible rank and revoke unused anchor guards. Host, disk, and
remote-store retention maintain independent eviction policies; local copy-out
checks GPU headroom before pinning a chain.

Compacting a single-child ancestor transfers its ordered page segment and
last-use fence to its sole child, bypasses it in the parent chain, and retires
only its snapshot. Descendant IDs, snapshots, and complete page chains remain
valid while the removed prefix stops matching lookups; branching ancestors and
directly pinned checkpoints keep their snapshots. Contract padding sentinels
must never address another request's writable state.

## Multimodal identity

The chained prefix digest incorporates conditioning identities where inputs
enter the token stream. Image identity covers the complete decoded
representation consumed by its preprocessing profile, the profile settings, and
the model and token layout; appending another image preserves earlier prefix
digests. Encoded-source keys (declared encoding and source bytes) are separate
and accelerate description lookup. Placeholder token IDs alone do not identify
model state.

Canonical positions, token dependencies, and feature indices describe the whole
prompt. Admission derives an execution plan from the selected GPU or host
checkpoint's consumed endpoint; only inputs whose dependency spans extend past
that endpoint require preprocessing and vision replay. Selected features occupy
contiguous storage from zero without changing prompt identity. CPU descriptions
and prepared tensors use host retention tiers with independent eviction:
checkpoints need no image tensors to resume past an image span, prepared tensors
stay reusable when surrounding text changes, and requests retain reconstructible
encoded sources across preemption and restore failure to replan against a
shallower prefix.
