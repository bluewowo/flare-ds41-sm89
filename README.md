# DeepSeek-V4.1-Flash-1017 on 8× Unlocked RTX 4090 D 48 GB (SM89) with Flare

Reproducible build, export, serving, PCIe host-tuning, and benchmark kit for
running **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (552B MoE / 769B with Engram,
MoonViT Vision ON, DSpark MTP-7 speculation, RAM-resident Engram) at **TP8** on
**8× unlocked NVIDIA GeForce RTX 4090 D 48 GB (AD102 / SM89)** — approximately
half the price of a 4× RTX PRO 6000 Blackwell Max-Q build — using our SM89 port
of Local Inference Lab's Flare + NVIDIA Hyperflare + FlashInfer (`b12x`) stack.

Upstream Flare / `b12x` targets Blackwell (`SM120`/`SM121`). This port adds
native **Ada Lovelace (`SM89`)** kernel, collective, recipe, and runtime support
plus portable multi-GPU Flare & Helios improvements across three forks:

| Fork (Branch: `sm89-4090d-tp8`) | Upstream | Release Commit | Key Additions |
|---|---|---|---|
| [`hughmadden/flashinfer`](https://github.com/hughmadden/flashinfer/tree/sm89-4090d-tp8) | `local-inference-lab/flashinfer` | `16d1b4dd5` | `Sm80CpAsyncPipeline`, unpadded 32-aligned SM89 W4A8 MXFP4 MoE decode/prefill (`I_local=288`, inline CSF, Stream-K, 0-ULP burst stores, 114-SM `TopKReduce`), K32 MXFP8/BF16 dense GEMM & Stream-K/Split-K GEMV, native SM89 compressed sparse MLA & FP8 QK MMA, hardware-redux `route_topk`, dual-socket (4+4) PCIe Gen4 collectives (Hier-4+4 INT7 Oneshot, adaptive `i6_ring`/`i4_ring` CE-DMA, 4-band bidirectional RingGather), discovery lock release (`#150`), and `mla_compress` `@program_cache` (`#67`) |
| [`hughmadden/hyperflare-recipes`](https://github.com/hughmadden/hyperflare-recipes/tree/sm89-4090d-tp8) | `local-inference-lab/hyperflare-recipes` | `6bf50870e` | DeepSeek-V4.1-Flash TP8 Lean VRAM layout, SM89 routing/collective wiring, TP8/TP4 32-row aligned row-sharded prefill & attention (`--row-shard-prefill --row-shard-attention`), scratch-arena `PreparedFusedSwiGLUDown` lifecycle (`#46` C4, `+131k` live KV), pre-slot fused mHC validation (`#47` C3), CSF fixture fix (`#57`), FP8 MLA unlock, DSpark + copy-verify wiring |
| [`hughmadden/hyperflare-inference`](https://github.com/hughmadden/hyperflare-inference/tree/sm89-4090d-tp8) | `NVIDIA/hyperflare-inference` | `65d2016e2` | SM89 / `ad102` platform gating across Ignition, Helios, Heliopause & Flare CLI, NUMA-pinned rank & Engram threads, `cuDeviceCanAccessPeer` Linux doctor P2P fallback, coalesced async HtoD (`+13.7%` C1), `18.1×` faster CUDA graph capture (`#559`, `687.2 s → 37.9 s`), multi-rank prep deadlock/header fixes (`#546/#558`), Prometheus histograms/KV gauges & `--enable-per-request-metrics` (`#548/#549/#560`), Engram `io_uring` (`#561`), and Selene NVMe prefix-cache coalescing (`#496/#497`) |

See [`report/index.html`](report/index.html) for the full interactive engineering
report (gain-attribution donuts, hardware economics, architecture diagrams, and
optional shipped configs) and [`report/hero.png`](report/hero.png) for the
`3200×1800` summary chart card.

---

## Performance Snapshot (Shipped Default Build vs Blackwell)

Measured live with the identical benchmark script (`scripts/bench_flare_ds41.py`)
on official `deepseek-ai/DeepSeek-V4.1-Flash-1017` (MoonViT Vision ON, DSpark
MTP-7, RAM-resident Engram, `C=32`). Both local rigs ran un-capped at their full
stock hardware VBIOS TDP (`425 W` on RTX 4090 D, `300 W` on RTX PRO 6000 Max-Q):

| Workload / Metric | **8× RTX 4090 D 48 GB** *(Shipped Default · 425 W TDP)* | **Our 4× PRO 6000 Max-Q** *(300 W TDP · latest Flare)* | **Ada vs Max-Q** | **LIL 4× PRO 6000 WkStn** *(600 W · published ref)* | **Ada vs LIL Ref** |
|---|---:|---:|---:|---:|---:|
| **Single-stream decode (C1)** | **443.9 tok/s** | 404.0 tok/s | **109.9%** (`1.10×`) | 460.1 tok/s | **96.5%** |
| **Coding C1 (2,048 Tetris)** | **594.8 tok/s** | 559.8 tok/s | **106.3%** (`1.06×`) | 612.4 tok/s | **97.1%** |
| **Batch decode · C4** | **817.0 tok/s** | 756.6 tok/s | **108.0%** (`1.08×`) | 866.3 tok/s | **94.3%** |
| **Batch decode · C8** | **1,086.4 tok/s** | 1,120.9 tok/s | **96.9%** | 1,120.5 tok/s | **97.0%** |
| **Batch decode · C16** | **1,384.6 tok/s** | 1,500.2 tok/s | **92.3%** | 1,384.3 tok/s | **100.0%** |
| **Batch decode · C32** | **1,683.1 tok/s** | 1,834.8 tok/s | **91.7%** | 1,743.4 tok/s | **96.5%** |
| **Cold prefill · 8k** | **25.2k tok/s** | 30.0k tok/s | 83.9% | 44.7k tok/s | 56.3% |
| **Cold prefill · 16k** | **29.5k tok/s** | 32.6k tok/s | **90.6%** | 51.3k tok/s | 57.5% |
| **Cold prefill · 32k** | **31.4k tok/s** | 36.0k tok/s | 87.2% | 57.0k tok/s | 55.1% |
| **Cold prefill · 64k** | **31.9k tok/s** | 38.8k tok/s | 82.3% | 59.1k tok/s | 53.9% |
| **Cold prefill · 128k** | **31.6k tok/s** (`3.91 s` TTFT) | 39.7k tok/s (`3.11 s` TTFT) | 79.6% | 57.9k tok/s | 54.6% |
| **Stock VBIOS TDP · active avg** | 425 W · `253–264 W` avg (`~2.04 kW` agg) | 300 W · `258.3 W` avg (`~1.03 kW` agg) | `~2×` agg W | 600 W TDP (`2.4 kW`) | — |
| **Peak temp · avg SM clock** | `71–75 °C` · `2,621–2,737 MHz` | `56 °C` · `2,218 MHz` | — | — | — |
| **Live GPU KV pool (C=32)** | **2.50M tokens** (`237` slots) | `~18.3M` tokens (`1,731` slots) | `0.14×` | `~20.8M` (96 GB) | — |
| **Graph capture (137 graphs)** | **37.9 s** (`18.1×` vs `687.2 s`) | — | — | — | — |
| **MoonViT Vision tower** | **ON** (4 image slots) | ON | parity | ON | parity |

All verified runs passed greedy math (`17 * 23 = 391`) and MoonViT red 64×64 PNG
vision checks (`PASS`) with zero runtime or thermal errors.

**Honest tradeoffs vs 4× RTX PRO 6000 Blackwell Max-Q:** roughly `~2×` aggregate
GPU power draw (`~2.04 kW` across 8 cards vs `~1.03 kW` across 4 Max-Q cards,
even though each 4090 D naturally averages `~253–264 W` well below its 425 W TDP),
a smaller live GPU KV pool (`2.50M` vs `~18.3M` tokens in default mode), an
8-slot dual-socket 4U PCIe Gen4 chassis, and no OEM warranty on 48 GB clamshell
cards.

---

## Optional Shipped Configurations

Every headline figure above uses our single shipped default build
(`ROW_SHARD_ATTENTION=1`, `DMA_FP8=i6_ring`, MoonViT Vision ON, full stock
425 W TDP). Four optional toggles are shipped for workloads with different
priorities:

| Toggle | Default | What Flipping It Does | Measured Tradeoff | When to Use |
|---|---|---|---|---|
| `ROW_SHARD_ATTENTION=0` (omit `--row-shard-attention`) | `1` (ON) | Switches to **Large-KV mode**, freeing `1.90 GiB/GPU` of replicated encoder attention weights for KV cache | **Doubles live KV to `4.79M` tokens** (`4.71 GiB/GPU`), `7.50 ms` C1 step latency, `1,370.0` C16 / `1,674.4` C32; cold 128k prefill drops `31.6k → 16.7k tok/s` | Many long concurrent multi-turn sessions where KV retention outweighs cold TTFT |
| `DMA_FP8=i4_ring` (`B12X_PCIE_DMA_FP8=i4_ring`) | `i6_ring` | Compresses large prefill ring collectives from near-lossless 6-bit down to 4-bit block-scaled payloads | **`+6.4%` cold prefill** across all lengths (`31.1k` 16k, `33.9k` 64k, `33.5k` 128k / `3.69 s` TTFT = `84.3%` Max-Q; `596.7` Coding 2k), with higher 4-bit wire quantization noise | Latency-critical long-context ingestion where 4-bit collective quantization is acceptable |
| `HISTORY_DRAFTS=1` vs `0` (`--history-drafts` / `--no-history-drafts`) | Selectable at serve time | Toggles Suffix Automaton (SAM) prompt-history drafting + wide `--copy-verify-shapes` | `1` lifts interactive coding/edit acceptance (`594.4` Coding 2k, `420.2` C1, `817.0` C4); `0` removes host lookup overhead for peak C16/C32 batch (`1,384.6` / `1,683.1`) | `1` for IDE/coding agents; `0` for peak high-concurrency batch serving |
| `--enable-per-request-metrics` (`FLARE_EXTRA_ARGS`) | OFF (Prometheus `/metrics` always ON) | Includes per-request TTFT, ITL, and TTFR fields in JSON responses | Negligible CPU overhead; `0` errors under mixed concurrency | Client-side SLA logging or per-call telemetry |

---

## Hardware & Host Prerequisites

- **GPUs:** 8× NVIDIA GeForce RTX 4090 D 48 GB (`SM89` / AD102, 114 SMs, ~44.99 GiB
  ECC-usable VRAM per GPU, 384 GB aggregate VRAM) running at full stock 425 W TDP.
  Enable **Above 4G Decoding** and **Resizable BAR (64 GiB BAR1)** in BIOS on all 8 slots.
- **Interconnect:** Dual-socket (4+4) or single-socket PCIe Gen4 x16 host with
  direct GPU-to-GPU PCIe P2P (`56 / 56` directed P2P pairs enabled).
- **Host RAM:** **>= 512 GiB recommended** (`1 TiB` ideal) to keep Engram
  embedding tables resident in host RAM (`--embedding-table-storage ram`) with
  NUMA-local rank buffers.
- **Storage:** Fast local NVMe (>= 1.5 TB free recommended) for the ~476 GiB
  official checkpoint, exported runtime core cache, and compiled kernel cache.
  Keep `core_cache`, `kernel_cache`, and `export_staging` on the **same
  filesystem** so Flare can zero-copy hardlink immutable weight blobs.
- **OS & Runtime:** Linux `x86_64`, NVIDIA driver supporting CUDA 13.2+, and
  Docker with the NVIDIA Container Toolkit.

### Note on `gpu-unlock-ada` & PCIe Host Tuning

1. **Ada Lovelace unlock (`gpu-unlock-ada`):** Stock consumer GeForce drivers
   throttle FP32-accumulated BF16/FP8 Tensor Core rates and disable GPU-to-GPU
   PCIe P2P on Ada Lovelace (`SM89`) GPUs (`cudaDeviceCanAccessPeer == 0`).
   Restoring full Tensor Core throughput and `56/56` direct P2P requires an
   open GPU kernel module build such as `gpu-unlock-ada` on the host. This
   repository does **not** ship kernel binaries; verify P2P on your host with
   `./scripts/probe_topology.sh`.
2. **PCIe ACS, `MaxReadReq`, and Relaxed Ordering:** On multi-socket servers,
   PCIe Access Control Services (ACS) forces P2P transfers to bounce through the
   CPU IOMMU, cutting collective throughput dramatically. On a dedicated
   single-tenant compute host, disabling ACS on GPU upstream bridges, raising
   `MaxReadReq` to `4096B`, and loading the NVIDIA driver with
   `NVreg_EnablePCIERelaxedOrderingMode=1 NVreg_EnableResizableBar=1` (plus
   `NCCL_P2P_LEVEL=SYS`) unlocks full PCIe Gen4 P2P bandwidth. See
   [`scripts/tune_pcie_host.sh`](scripts/tune_pcie_host.sh) and always preview
   with `--dry-run` first.

---

## Step-by-Step Reproduction

### 1. Probe Your Host Topology (Read-Only)

Clone this repository on your Linux host and inspect your GPU PCIe / NUMA layout:

```bash
git clone https://github.com/hughmadden/flare-ds41-sm89.git
cd flare-ds41-sm89
./scripts/probe_topology.sh
```

### 2. Optional: Apply PCIe Host Tuning (Dedicated Hosts Only)

Inspect current ACS / `MaxReadReq` / NVIDIA module parameters and preview any
changes before touching hardware registers:

```bash
./scripts/tune_pcie_host.sh status
sudo ./scripts/tune_pcie_host.sh apply --dry-run
```

If you accept the single-tenant IOMMU/ACS trade-off and want to apply:

```bash
sudo ./scripts/tune_pcie_host.sh apply
# Optional: write /etc/modprobe.d/99-flare-pcie-p2p.conf for next driver reload/reboot:
# sudo ./scripts/tune_pcie_host.sh apply --write-modprobe
```

To revert: `sudo ./scripts/tune_pcie_host.sh rollback`.

### 3. Build the Docker Image

The `Dockerfile` uses `nvidia/cuda:13.2.1-devel-ubuntu24.04`, Rust `1.94.1`,
Python `3.12` + `uv 0.11.3`, builds the native Rust `flare` binary and
`flare-heliopause` extension, and installs all three SM89 forks at
`sm89-4090d-tp8`:

```bash
docker build -t flare-ds41-sm89:latest .
```

You can override any fork URL or git ref via `--build-arg`
(`FLASHINFER_REPO`, `FLASHINFER_REF`, `HYPERFLARE_RECIPES_REPO`,
`HYPERFLARE_RECIPES_REF`, `HYPERFLARE_INFERENCE_REPO`,
`HYPERFLARE_INFERENCE_REF`).

### 4. Download the Official Hugging Face Checkpoint

Download `deepseek-ai/DeepSeek-V4.1-Flash-1017` (~476 GiB) to fast NVMe:

```bash
mkdir -p /data/models /data/flare-cache
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
    --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
    --local-dir /data/models/DeepSeek-V4.1-Flash-1017
```

### 5. Verify P2P Bandwidth & Customize Topology Knobs

Run the P2P bandwidth probe inside the container to verify `56 / 56` P2P paths
and identify any slower cross-socket links on your motherboard:

```bash
docker run --rm --gpus all --ipc host \
    --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined \
    -e NCCL_P2P_LEVEL=SYS \
    flare-ds41-sm89:latest \
    /opt/flare-sm89/scripts/probe_topology.sh --p2p-bw
```

> **Important Docker flags:** `--ipc host`, `--ulimit memlock=-1:-1`, and
> `--security-opt seccomp=unconfined` are required so CUDA IPC/P2P handles and
> Linux NUMA `mbind`/`move_pages` syscalls succeed inside the container.

### 6. Export the TP8 SM89 Runtime Core (Vision ON)

Exporting compiles the CuTe-DSL SM89 kernels, captures all 137 CUDA graphs
(`37.9 s`), stages immutable weight blobs, and signs the runtime core with an
auto-generated local development Ed25519 key under `$CACHE_DIR/home/.config/flare/`:

```bash
docker run --rm --gpus all --ipc host \
    --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined \
    -v /data:/data \
    -e MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017 \
    -e CACHE_DIR=/data/flare-cache \
    -e RING_ORDER="0,1,2,3,5,7,6,4" \
    flare-ds41-sm89:latest \
    /opt/flare-sm89/scripts/export_ds41_tp8_sm89.sh
```

Key flags enabled by default in `export_ds41_tp8_sm89.sh`:
- `--image-concurrency 4` — keeps the **MoonViT vision tower enabled**
- `--row-shard-prefill` + `--row-shard-attention` (`ROW_SHARD_ATTENTION=1`) — balanced default (`2.50M` live KV, `31.6k` 128k prefill)
- `--copy-verify-shapes 1x16,1x24,2x16,4x16` (`COPY_VERIFY_SHAPES`) — wide copy-verify graphs for `--history-drafts` SAM drafting
- `--expert-scale-compression csf` — lossless compressed scale format for W4A8 MoE
- `--markov-head-quantization fp8` — FP8 Markov / DSpark draft head
- `--vocabulary-parallel-sampling` — TP8 vocabulary-parallel sampling
- `--mtp-draft-tokens 7 --mtp-only` — DSpark MTP-7 speculative decoding

Pass `--autotune-effort default` at the end for full `b12x` autotuning (cached
across re-exports) or `--reuse-weights` on re-exports.

### 7. Serve with Native Rust `flare`

```bash
docker run --rm -it --gpus all --ipc host \
    --ulimit memlock=-1:-1 \
    --security-opt seccomp=unconfined \
    -p 127.0.0.1:8000:8000 \
    -v /data:/data \
    -e CACHE_DIR=/data/flare-cache \
    -e HOST=0.0.0.0 \
    -e PORT=8000 \
    flare-ds41-sm89:latest \
    /opt/flare-sm89/scripts/serve_ds41_tp8_sm89.sh
```

Wait until `curl -sf http://127.0.0.1:8000/health` returns `200 OK`.

### 8. Run the Verification & Benchmark Suite

Verify `/health`, greedy math (`17 * 23 = 391`), MoonViT image understanding
(solid red 64×64 PNG), unique-prompt C1–C32 decode throughput, coding C1, and
the 8k–128k cold prefill ladder:

```bash
python3 scripts/bench_flare_ds41.py \
    --url http://127.0.0.1:8000 \
    --model auto \
    --output bench-sm89.json
```

---

## Environment Variable Reference

Most hardware-specific tuning is controlled by environment variables read at
**export time** (baked into the captured CUDA graphs):

| Variable | Default (SM89 TP8) | Format / Values | Purpose |
|---|---|---|---|
| `B12X_PCIE_DMA_RING_ORDER` | `0,1,2,3,5,7,6,4` | Comma-separated permutation of `0..7` | 1D CE-DMA ring order whose two cross-socket edges traverse your fastest full-rate socket-to-socket links. |
| `B12X_PCIE_DMA_TWIN_PAIRS` | `0:4,1:6,2:5,3:7` | Four disjoint `a:b` pairs covering `0..7` | Cross-socket twin bijection used by Hier-4+4 Butterfly, 2-Phase DMA, and RingGather. |
| `B12X_PCIE_DMA_SOCKET_RINGS` | `0,1,2,3;4,5,6,7` | `r0,r1,r2,r3;r4,r5,r6,r7` | Two 4-GPU intra-socket ring orders separated by `;`. |
| `B12X_PCIE_DMA_SCHEDULE` | `auto` | `auto`, `ring`, `hier4x2` | Master CE-DMA schedule policy (`auto` picks Butterfly for small RS and pipelined Ring1D for larger prefill payloads). |
| `B12X_PCIE_DMA_HIER4X2` | `auto` | `auto`, `1`/`2phase`, `butterfly`, `0`/`off` | Controls Dual-Socket Hier-4+4 collectives. Set `0` on **single-socket / flat-switched** 8-GPU chassis to force flat 1D ring collectives. |
| `B12X_PCIE_DMA_HIER4X2_STAGED` | `0` (bidirectional) | `0`/`bidir`, `1`/`staged` | When `1`, splits cross-socket Phase 2 DMAs into two unidirectional waves on half-duplex fabrics. |
| `B12X_PCIE_DMA_FP8` | `i6_ring` in `export_ds41_tp8_sm89.sh` (`0` in library) | `0`, `i6_ring`, `i4_ring`, `i8_ring`, `mx_ring`, … | Wire-compressed CE-DMA collective codec (`i6_ring` default; `i4_ring` optional +6.4% prefill overdrive; `0` lossless BF16). |
| `B12X_ONESHOT_HIER4X2_QUANT` | `0` (BF16 lossless) | `0`/`off`, `auto` (≥40 KiB), `1`/`i7`, or byte threshold | INT7 wire compression for small-payload Hier-4+4 sentinel AllReduce (decode/verify). |
| `CUDA_DEVICE_MAX_CONNECTIONS` | `32` | integer | Allows concurrent CE-DMA and compute streams without hardware work-queue serialization. |
| `NCCL_P2P_LEVEL` | `SYS` | `SYS` | Permits cross-socket PCIe P2P transfers during collective initialization. |

### Adapting to Different 8-GPU Topologies

- **Dual-socket 4+4 (AMD EPYC / Intel Xeon, direct-attach):** Run
  `./scripts/probe_topology.sh --p2p-bw`. Group the 4 GPUs on NUMA 0 and the 4
  GPUs on NUMA 1 into `B12X_PCIE_DMA_SOCKET_RINGS`, pair the 4 fastest
  cross-socket edges into `B12X_PCIE_DMA_TWIN_PAIRS`, and set
  `B12X_PCIE_DMA_RING_ORDER` so the two socket-crossing hops (`idx 3 -> 4` and
  `idx 7 -> 0`) use full-rate links.
  *(Portability note: four low-level CuTe-DSL helpers in `flashinfer` —
  `_oneshot_cute.py`, `_dcp_a2a_cute.py`, `_ring_gather_cute.py:260`, and
  `pcie_dma.py:3526` — currently default to the `0:4,1:6,2:5,3:7` /
  `0,1,2,3,5,7,6,4` dual-socket permutation; update those constants as well if
  your motherboard has a different cross-socket fast-twin layout.)*
- **Single-socket / PCIe-switch 8-GPU chassis (e.g., dual PEX89000 switches):**
  Try `B12X_PCIE_DMA_HIER4X2=0` (or match the two 4-GPU switch groups as the two
  "sockets" in `B12X_PCIE_DMA_SOCKET_RINGS` and `B12X_PCIE_DMA_TWIN_PAIRS`).

---

## Credits & License

This repository is licensed under [Apache-2.0](LICENSE). See
[ATTRIBUTION.md](ATTRIBUTION.md) for complete upstream license notices and
acknowledgments covering:

- **Local Inference Lab** (Flare, `hyperflare-recipes`, `flashinfer` / `b12x`)
- **NVIDIA Hyperflare** (`hyperflare-inference`: Ignition, Helios, Heliopause, Flare CLI)
- **FlashInfer** & **`b12x`** contributors
- **DeepSeek AI** (`deepseek-ai/DeepSeek-V4.1-Flash-1017`)
- **NVIDIA CUTLASS / CuTe-DSL**
- **`gpu-unlock-ada`**
- **Gemini 4 Neon**
