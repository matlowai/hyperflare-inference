---
name: helios-lifecycle
description: Check Helios scheduler, response ownership, checkpoint cache, offload, and threaded rank lifecycles with TLA+ and Rust conformance, and completion/state-view validators with Kani. Use when changing admission, output buffering, response lifetime, speculation, cancellation, fences, generations, cache compaction, snapshot aliases, offload aggregation, drain handling, readiness, or validation arithmetic.
---

# Helios lifecycle

Use [verification/helios-lifecycle/README.md](../../../verification/helios-lifecycle/README.md) for covered Rust entry points, bounds, assumptions, and tool setup, and [docs/verification.md](../../../docs/verification.md) to choose checks by property.

Run TLA+ models and Rust trace conformance from the repository root (no GPU or checkpoint needed):

```sh
python3 verification/helios-lifecycle/check.py --tlc-jar /path/to/tla2tools.jar
```

Supply `--java` or `--target-dir` as needed. In an idle worktree, run with `--mutations` when changing safety guards to verify deliberate model and Rust faults fail, then confirm source restoration and clean rerun.

For completion-vector/contract validation, state-view geometry, core parameters, async-transfer ring validation, core schema arithmetic, or output-parser sequential helpers, run Kani (with the pinned `0.68.0` setup in the README) and the manifest-lookup diagnostic test:

```sh
cargo kani --manifest-path helios/Cargo.toml --features runtime-core --lib
cargo test --locked --manifest-path helios/Cargo.toml --lib \
  model::contract::tests::state_view_validation_resolves_buffers_and_preserves_storage_errors -- --exact
```

When installed externally, use pstack's `statechart` skill to interpret TLC results and `maintain-formal-verification-skill` when covered Rust drifts from its model. Replay counterexamples against production Rust methods: fix genuine modeling errors from implementation behavior, preserve valid failing properties, and report runtime defects. A passing abstract model does not establish Rust conformance or CUDA correctness—report bounds, observed-edge results, mutations, and unrun execution checks.
