# X Post Copy — The RTX 4090 Unlock Changes the Value Proposition

> **Image attachment:** `./hero.png` (3200×1800 summary chart card generated from `./hero.html`)

---

## Main Post (Single-Post Version)

The RTX 4090 unlock (`gpu-unlock-ada`, restoring 2× full-rate FP32-accumulated BF16/FP8 Tensor Core throughput plus 56/56 direct PCIe P2P) paired with 48 GB clamshell RTX 4090 D cards has changed the value proposition for local frontier inference.

Eight 48 GB RTX 4090 D blower cards deliver the same 384 GB VRAM and 91% of the aggregate memory bandwidth (~6.55 vs ~7.17 TB/s) of 4× RTX PRO 6000 Blackwell 96 GB — at approximately half the price of a 4× RTX PRO 6000 Blackwell Max-Q build (and even further below a 600 W Workstation build).

We ported Local Inference Lab's Flare stack onto 8× unlocked RTX 4090 D 48 GB (dual-socket PCIe Gen4, full 425 W stock TDP) running official `deepseek-ai/DeepSeek-V4.1-Flash-1017` (552B MoE, MoonViT Vision ON, 2.50M live KV) and benchmarked it head-to-head with the same script against our own 4× RTX PRO 6000 Blackwell Max-Q server (full 300 W TDP, PCIe Gen5, latest Flare) alongside LIL's published 600 W Workstation reference:

• Single-stream & low-concurrency decode: C1 443.9 tok/s (1.10× our 300 W Max-Q at 404.0; 96.5% of LIL's 600 W Workstation), Coding 2k Tetris 594.8 (1.06× Max-Q at 559.8; 97.1% WkStn), C4 817.0 (1.08× Max-Q at 756.6)
• Heavy batch decode: C8 1,086.4 (96.9% Max-Q), C16 1,384.6 (92.3% Max-Q; 100.0% of LIL's 600 W Workstation at 1,384.3), C32 1,683.1 (91.7% Max-Q; 96.5% WkStn)
• Cold prefill: 29.5k tok/s at 16k (90.6% Max-Q), 31.9k at 64k (82.3% Max-Q), and 31.6k at 128k (79.6% Max-Q — 3.91 s vs 3.11 s TTFT)

Real tradeoffs stated plainly: 8 cards draw roughly 2× total GPU power (~2.04 kW active avg across 8 GPUs vs ~1.03 kW across 4 Max-Q cards, even though each 4090 D naturally averages ~253–264 W at 71–75 °C well under its 425 W stock TDP), leave a smaller live GPU KV pool (2.50M vs ~18.3M tokens), require an 8-slot dual-socket 4U chassis, and carry no OEM warranty.

The engineering spans three layers:
1. SM89 / 4090 D kernels: unpadded 32-aligned W4A8 MXFP4 MoE (`I_local=288`) removes a +11.49 GiB/GPU ceil-tiling OOM, paired with K32 MXFP8 dense GEMM/GEMV and native SM89 MLA.
2. Dual-socket PCIe Gen4 topology: ACS OFF / MRRS 4096 B / RO=1, Hier-4+4 INT7 Oneshot (20.6 µs at M=32), near-lossless 6-bit `i6_ring` DMA, and 4-band bidirectional RingGather avoid 7×–16× multi-target BAR1 cliffs.
3. Generic Flare & Helios improvements (for any multi-GPU rig): TP8/TP4 32-row prefill alignment (+9.5% 16k prefill), coalesced async HtoD (+13.7% C1), 18.1× faster CUDA graph capture (687.2 s → 37.9 s), SwiGLU scratch-arena KV recovery (+131k live KV), Prometheus TTFT/ITL/TTFR histograms, Engram `io_uring`, and Selene NVMe read coalescing.

Full report with gain-attribution breakdown, optional shipped configs, and reproducible setup:
<REPORT_URL>

Code (`sm89-4090d-tp8` branches):
github.com/hughmadden/flare-ds41-sm89

Credit to Local Inference Lab (Flare / b12x / CSF), NVIDIA (Helios / CuTe-DSL), DeepSeek, and `gpu-unlock-ada`.

---

## Optional Follow-Up Thread (3 Short Replies)

### Reply 1/3 — Where the Speed Came From
Stock Flare had no working SM89 recipe; breaking down the pure engineering gains across four sequential optimization stages shows where the speedup actually came from:
• C32 decode (+899.0 tok/s, 2.15× engineering lift): Host PCIe tuning (40.1%) + SM89 kernels & dual-socket collectives (37.4%) + INT7 Oneshot, `i6_ring` DMA, bidirectional RingGather, Stream-K MoE & Helios (22.5%).
• 128k cold prefill (+16.3k tok/s, 2.06× engineering lift): SM89 FP8 MLA & MoE prefill kernels (77.0%) + `i6_ring` DMA, bidirectional RingGather, 32-row alignment & Helios HtoD (20.2%) + host PCIe tuning (2.8%).

### Reply 2/3 — SM89 Fit & Dual-Socket PCIe Gen4 Physics
At TP8, `moe_intermediate_size = 2304 / 8 = 288`. Stock `b12x` requires 64/128 alignment and pads +33.3% (+11.49 GiB/GPU → 48.07 GiB weights = instant OOM). Unpadded 32-aligned W4A8 MoE + lossless CSF scales + lean TP8 weight layout fits 552B + MoonViT Vision into 48 GB × 8 with 2.50M live KV tokens in the shipped default build.

A 56-pair CUDA-Graph P2P probe exposed a 7×–16× multi-target BAR1 write cliff and a half-rate `GPU7 → S0` edge (10.2 vs 22.4 GB/s). Routing an optimal 1D ring (`0→1→2→3→5→7→6→4→0`), fast twins (`0↔4, 1↔6, 2↔5, 3↔7`), INT7 decode AllReduce (`cos = 0.99987`), and 4-band bidirectional RingGather cleared both bottlenecks.

### Reply 3/3 — Generic Flare & Helios Wins + Shipped Optional Configs
Several gains benefit Blackwell and Hopper deployments directly: relaxing TP8/TP4 row-shard prefill alignment (128 → 32 rows) unlocks 5/7 TP8 capacities (+9.5% 16k prefill); coalesced per-rank `cuMemcpyHtoDAsync_v2` lifts C1 +13.7%; deferring export GC cuts 137 graph captures 18.1× (687.2 s → 37.9 s); and SwiGLU scratch-arena release frees 113.6 MiB/GPU (+131k live KV).

We also ship clean optional toggles documented in the report: omit `--row-shard-attention` for Large-KV mode (4.79M live KV, 2× capacity), enable `B12X_PCIE_DMA_FP8=i4_ring` for +6.4% cold prefill overdrive (33.9k 64k / 33.5k 128k), or toggle `--history-drafts` for interactive coding vs batch serving.
