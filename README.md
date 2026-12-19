> [!WARNING]
> **Experimental Engine Fork (`MATLOWAI / KVDeck & KVLink`):**
> This repository (`matlowai/hyperflare-inference`) is an active, drastic experimental research fork of [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (synced through upstream v0.7.6+ `f8be69c0`, with **~91 changed files / `+40.0k` insertions**) exploring composable virtual-memory KV bricks (`.kvb` / `KVB3`), mid-bus copy-on-write patching/eviction/rewind, Löwdin-orthonormalized recurrent GDN state composition, `Keystone-KVB`, `Lightning-5M` sparse memory scanning (`5M`-token parity verified), multi-architecture profiles (`Qwen4`, `Inkling 2`, `Mistral5NoPeGdp`), in-place VRAM PEFT LoRA patching, and the landed Zero-ASR Project Chimera `audio_embeds_spans` continuous audio-embedding ingest seam (`VisionFeatureState.arena`, zero core re-export, zero extra VRAM).
>
> - **Not affiliated with or endorsed by NVIDIA.** All upstream copyrights, [Apache 2.0](LICENSE), and [NOTICE](NOTICE) / [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) attributions remain intact.
> - **Not ready for upstreaming:** This is a fast-moving, invasive engine research branch. APIs, wire formats, and kernel layouts will continue to evolve and **will not be ready for upstreaming into mainline Hyperflare for quite some time until the architecture stabilizes**.
> - See **[KVDECK_FORK_CHANGES.md](KVDECK_FORK_CHANGES.md)** for the full inventory of fork additions, HTTP endpoints, architecture profiles, live Blackwell verification receipts, and known rough edges.

---

<p align="center">
  <img src="docs/images/hyperflare.png" alt="Flare — ASCII wordmark above a supermassive solar flare" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

Hyperflare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs, built for
long conversations, coding agents, and repeated tool use. Its goal is to make
the memory, bandwidth, and compute in workstations and compact systems such
as DGX Spark go further, while keeping generation responsive.

This is a research prototype, and is made available via open-source to enable
technical collaboration and collect early feedback.

**Run a prepared model:** follow the [serving quickstart](QUICKSTART.md) for a
single machine or a cluster managed through Orbit. Serving requires no Python
or Ignition.

The design rests on a few principles:

- **Embrace the standard PyTorch ecosystem at build time; serve from Rust.**
  Ignition uses PyTorch, Transformers, and FlashInfer/b12x to load models,
  tune kernels, compile forwards, and capture CUDA graphs into a runtime core.
  Helios, the Rust runtime, serves that core without Python. Compilation and
  graph capture finish before serving.

- **Build on the model ecosystem.** Reuse canonical model implementations
  wherever their dataflow fits, and specialize the parts that need different
  layouts or execution. Model development keeps the tools and libraries that
  make the Python ecosystem productive.

- **Make memory and state explicit.** Plan buffers and execution capacities
  ahead of time. Treat conversation state—including recurrent state alongside
  KV caches—as a whole, so reuse, branching, and resuming preserve it correctly.

- **Keep the runtime small and shared.** Model recipes own model computation;
  the runtime owns scheduling, cache storage, and request handling. Core
  Ignition in this repository provides the recipe-free preparation library and
  CLI runner; official model recipes and reusable b12x model components live in
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
  A focused hardware and kernel stack keeps those boundaries manageable.

[vLLM](https://docs.vllm.ai/en/latest/) covers a much broader range of models,
hardware, and deployment patterns. Hyperflare trades that breadth for a focused
serving contract around selected models and local workloads. Hyperflare is not, and
will never be, a replacement for production inference engines like vLLM.

Think of Hyperflare as a specialized option when its hardware and model coverage
fit your machine.

To prepare a core from a checkpoint, follow [model preparation](docs/model-preparation.md)
and the official model recipes in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
For native Windows development and serving prebuilt model cores, follow
[Windows serving](docs/windows.md#build-and-test-on-windows).
See the [CLI guide](docs/cli-design.md) for configuration, the
[core principles](docs/core-principles.md) for the architectural boundary, and
[runtime core design](docs/runtime-core-design.md) and
[GPU prefix cache](docs/gpu-prefix-cache.md) for runtime architecture.

## Licensing and contributions

Hyperflare's project code is licensed under [Apache 2.0](LICENSE). Contributions
require the sign-off described in [CONTRIBUTING.md](CONTRIBUTING.md).
Third-party attributions are listed in [NOTICE](NOTICE); upstream terms remain
applicable to third-party code and assets.

The PyTorch-derived image resizing implementation in `helios/` retains the
[PyTorch BSD-style license](helios/licenses/PyTorch.txt), also distributed with
[Heliopause](heliopause/licenses/PyTorch.txt). The DeepSeek recipe assets in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
retain their MIT license. The
`heliopause/LICENSE` and `heliopause/NOTICE` symlinks refer to the root files for
Python package distribution.

Upstream chat templates are fetched with the model checkpoints and annotated
locally using bundled insertion patches. Gemma uses pinned Google sources.
The custom Kimi segmented renderer is included as project code. Downloaded
model assets and exported model cores retain their upstream terms; see
[frontend preparation](docs/model-development.md#sampling-and-frontend-metadata).
