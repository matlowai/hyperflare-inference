> [!WARNING]
> **Experimental Engine Fork (`MATLOWAI / KVDeck & KVLink`):**
> This repository (`matlowai/hyperflare-inference`) is an active, drastic experimental research fork of [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) (synced through upstream v0.7.6+ `f8be69c0`, with 97 changed files and about 41,000 added lines) exploring composable virtual-memory KV bricks (`.kvb` / `KVB3`), mid-bus copy-on-write patching/eviction/rewind, Löwdin-orthonormalized recurrent GDN state composition, `Keystone-KVB`, `Lightning-5M` sparse memory scanning (`5M`-token parity verified), multi-architecture profiles (`Qwen4`, `Inkling 2`, `Mistral5NoPeGdp`), in-place VRAM PEFT LoRA patching, and the landed Zero-ASR Project Chimera `audio_embeds_spans` continuous audio-embedding ingest seam (`VisionFeatureState.arena`, zero core re-export, zero extra VRAM).
>
> - **Not affiliated with or endorsed by NVIDIA.** All upstream copyrights, [Apache 2.0](LICENSE), and [NOTICE](NOTICE) / [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) attributions remain intact.
> - **Not ready for upstreaming:** This is a fast-moving, invasive engine research branch. APIs, wire formats, and kernel layouts will continue to evolve and **will not be ready for upstreaming into mainline Hyperflare for quite some time until the architecture stabilizes**.
> - See **[KVDECK_FORK_CHANGES.md](KVDECK_FORK_CHANGES.md)** for the full inventory of fork additions, HTTP endpoints, architecture profiles, live Blackwell verification receipts, and known rough edges.

---

## Run KVDeck on this fork

[KVDeck](https://github.com/matlowai/KVDeck) stores each file of a project as a piece of KV cache and joins the pieces for a question. That needs the `/v1/kv/*` routes of this fork. NVIDIA's own Flare does not have them, and this fork has no binary releases, so build it from source.

**What it was tested with**

| | Tested | Not tested |
|---|---|---|
| Card | RTX PRO 6000 Blackwell, 96 GB (450 W and Max-Q) | RTX 5090 and other Blackwell cards. The kernels that join files are built for SM120 only. On SM103, SM121 and older cards they do not run |
| Model | [WARMIND-Qwen4-35B-A3B-DUO](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202), revision `v2`, a community build of Qwen4-35B-A3B (43.8 GB, Apache-2.0, not gated) | Other models with KVDeck as it is today |
| System | Linux x86-64 | Windows, ARM |

**Build** (Rust 1.88 or newer, from [rustup.rs](https://rustup.rs): with the `cargo` packages of Ubuntu 24.04 the build stopped with an error; no CUDA toolkit; Ubuntu package names):

```sh
sudo apt update
sudo apt install git curl build-essential cmake ninja-build nasm \
  pkg-config protobuf-compiler libssl-dev liburing-dev python3-venv
# Rust, if you do not have it yet
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
git clone https://github.com/matlowai/hyperflare-inference
cd hyperflare-inference
cargo build --release --locked \
  --manifest-path flare-cli/Cargo.toml --bin flare
```

Checked on December 25, 2026 from a fresh archive of this fork with an empty crate cache (Linux x86-64, Rust 1.98): the build ran through in 1 minute 47 seconds on a processor with 128 threads. That is 18 minutes of processor time, so expect several minutes on a smaller one. It needs 1.5 GB of disk.

**Start.** The first start downloads the model (44 GB, into `~/.cache/flare`), shows who published it and asks you to approve the publisher (`jcartu`).

```sh
./flare-cli/target/release/flare run \
  jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 \
  --revision v2 --gpus 0 --max-concurrency 8 \
  --mtp-draft-tokens 7 --scheduler-policy throughput \
  --embedding-table-storage ram --port 8010
```

**Not run in this form.** We checked the build and that the download begins. Our own server runs the same code with the same model from a local folder and the same settings, with some caches limited by hand.

**Memory.** The model takes about 23 GB on the card, and the rest of the card holds stored files. `--embedding-table-storage ram` keeps a table of 20.5 GB in the computer's memory. With `--embedding-table-storage hybrid --embedding-table-cache-size 4G` most of it stays on the disk, and new text is read more slowly.

**Moving files to a disk** is off unless you ask for it at the start: `--kvlink-nvme-offload-dir` (they then go to `~/.cache/flare/kvlink-bricks`) or `--kvlink-nvme-offload-dir /a/folder`. A request can name a folder below it and no other. At most 20 GiB a day are written; `--prefix-cache-disk-max-write-gb-per-day` changes that.

**KVDeck**, in a second terminal and in your project's folder. It looks for the server on port 8010:

```sh
python3 -m venv ~/kvdeck
. ~/kvdeck/bin/activate
pip install "git+https://github.com/matlowai/KVDeck.git"
kvlink-studio --workspace .
```

Then open `http://127.0.0.1:8770/v2/`. `flare --version` names the commit it was built from, and `flare_build_info` in `/metrics` that of a running server; please add it when you report a fault. A build from an archive without the Git folder says `unknown`. KVDeck's tests with the real model ran on commit `de740725` with the three repairs that came after it.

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
