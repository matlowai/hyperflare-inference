# GPU performance work

Measure every optimization against a matched baseline with identical checkpoint,
GPU assignment, activation precision, graph capacity, sampling settings, cache
conditions, and completed work. Correctness failures block performance claims.
Before changing model or preparation code, read
[model development](model-development.md) and
[preparation development](preparation-development.md).

Use `ignition export` and `flare run CORE` for serving performance and
cross-runtime comparisons. `ignition debug-serve` (including native, `--direct`,
and `--eager` modes) retains preparation resources and different cache backing,
so its timings are strictly diagnostic. For rapid graph-latency iteration
without export or HTTP, `ignition bench` supports any recipe declaring
`Recipe.benchmark_world_sizes` (and optional `Recipe.speculation_study`),
timing complete prepared speculative rounds or exact
`--prefill --prefill-chunk-size N` chunk graphs over real tokenized contexts
with state restoration outside CUDA event timing. Its score is the equal-weight
arithmetic mean of per-case medians (lower is better), kept separate per GPU
class; see [the benchmark CLI](cli-design.md#gpu-graph-latency-benchmark). Graph
latency does not establish serving throughput or cross-runtime performance.

## Measurement and precision invariants

- **Full-step, all-rank GPU timing.** Measure complete graph duration including
  vocabulary projection, collectives, and sampling; under tensor parallelism,
  measure the interval spanning every rank. Collect kernel timelines with
  operator and layer attribution—host graph-launch traces alone cannot
  attribute GPU work.
- **Service verification and embedding storage.** Verify service gains with an
  exported core under `flare run CORE --embedding-table-storage ram` (including
  asynchronous row delivery), and measure disk delivery separately when disk is
  the deployment configuration. For matching batch and verification width, graph
  rounds per second equal
  `Δflare_speculative_rounds_total / Δflare_speculative_gpu_nanoseconds_total * 1e9`;
  emitted-token throughput also depends on draft acceptance.
- **Attribution and replay hygiene.** Separate GPU replay time, native
  scheduling/submission, and HTTP latency. Record raw measurements with full
  configuration, rerun noisy comparisons, and retain regressions. Verify
  allocation stability and scratch/input lifetimes under repeated native replay,
  poisoning reusable scratch after its last permitted use.
- **Precision contract.** Preserve model-required BF16 intermediate rounding,
  FP32 normalization statistics, and ATen reduction order. Read weight formats
  and calibrated scales from checkpoint metadata; never rescale or requantize
  weights to enable fusion.
- **Shape bands (`P`).** Measure every captured speculative shape: physical
  target rows `P` (`B × W` for rectangular catalogs, or packed target capacity)
  govern kernel-band transitions (such as small-row versus grouped expert
  kernels) and branch-overlap crossover points. Never infer serving speedup from
  draft depth or isolated component benchmarks alone; see
  [speculative execution](mtp-design.md).

## Cross-model scratch planning

Diagnose fixed device memory across the complete prepared graph catalog; the
target result is available KV capacity and graph latency from an exported core
under the intended serving configuration. Follow
[serving temporary lifetimes](preparation-development.md#serving-temporaries-and-concurrent-lifetimes):

1. **Establish a full-catalog baseline** with matching checkpoint, GPU, TP
   width, concurrency, prefill chunks, and speculative capacities. Record
   retained weights, explicit cache/request state, graph-pool storage, operator
   workspaces, allocator inactive blocks/padding, available KV capacity, and
   complete graph time—separating physical backing from virtual address space
   and preparation-only allocations from serving allocations.
2. **Attribute the largest excess allocation** to its owner and last consumer
   using the compiled schedule and stream joins (useful live data, retained
   constructor example, opaque operator allocation, graph-local tensor, or
   allocator fragmentation), comparing against required live overlap before
   adjusting any pool.
3. **Move graph-local temporaries into compiled forwards** (activations,
   metadata, outputs, workspaces) with explicit b12x reads, mutations, aliases,
   and side-stream dependencies so Inductor and the shared CUDA graph pool plan
   reuse. Keep immutable model tensors in `CoreStorage` persistent storage and
   cross-graph state in explicit storage; retire declaration examples and tuning
   workspace before compilation. Add a manual temporary planner only for a
   demonstrated lifetime or compiler constraint.
4. **Re-export and validate native replay** across the full catalog (alternating
   graph variants, inactive rows, speculative rollback, vision transitions, and
   TP joins) with disposable scratch zeroed or poisoned. Verify numerical
   references, repeated-replay allocation stability, fixed memory, available KV
   capacity, and complete graph latency; retain a memory reduction when latency
   is equal within measurement noise.
