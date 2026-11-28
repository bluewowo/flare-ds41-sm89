# X post copy

Image: `hero.png` (summary card, built from `hero.html`).

---

## Main post

We ported Local Inference Lab's Flare engine to Ada (SM89) and ran DeepSeek-V4.1-Flash-1017 (552B MoE, vision on) on 8× tensor-unlocked RTX 4090 D 48 GB in one dual-socket PCIe Gen4 server. No NVLink.

Against our 4× RTX PRO 6000 Max-Q (300 W), same model, same benchmark script, shipped build:
• Single stream: 377.0 vs 404.0 tok/s (93%)
• Coding, 2k tokens: 541.8 vs 559.8 (97%)
• 4 streams: 767.6 vs 756.6 (101%)
• 16 streams: 1,334.0 vs 1,500.2 (89%)
• 32 streams: 1,610.9 vs 1,834.8 (88%)
• 128k cold prompt: 3.92 s vs 3.11 s to first token (79%)

By our estimate the hardware costs about half as much. The tradeoffs: ~2× the GPU power (~2.04 vs ~1.03 kW), a 2.50M-token KV cache vs ~18.3M, an 8-GPU chassis, and no OEM warranty.

Report: https://turquoisebay.ai/share/flare-ds41-sm89/
Code: github.com/hughmadden/flare-ds41-sm89

Built on Local Inference Lab (Flare, b12x, CSF), NVIDIA (Hyperflare, CuTe-DSL), DeepSeek and gpu-unlock-ada.

---

## Optional replies

### 1/3: fitting the model
At TP8 each expert has 288 channels per GPU. Blackwell kernels pad that to a multiple of 128: +11.49 GiB of zeros per card, and the model no longer fits. Our SM89 MoE kernel reads unpadded 32-aligned MXFP4 weights (288 = 9 × 32). With lossless compressed scales and a sharded embedding, the full model, vision tower and 2.50M KV tokens fit in 8 × 48 GB.

### 2/3: PCIe Gen4, two sockets
A 56-pair P2P probe found writes collapse to 1.5–3.7 GB/s when a GPU pushes to two or more peers at once, and one slow cross-socket edge (10.2 GB/s). Decode all-reduces now reduce inside each socket first, so only a quarter of the vector crosses, between fixed twin pairs, compressed to INT7. Large prefill collectives use copy-engine DMA around a ring that skips the slow edge. The host PCIe settings alone (ACS off, MaxReadReq 4096, relaxed ordering) raised C16 by 75%.

### 3/3: fixes for any multi-GPU Flare
Prefill shard alignment 128 → 32 rows (+9.5% at 16k), per-rank host-to-device uploads (+13.7% single stream on that build), no garbage collection during graph capture (687 s → 38 s for 137 graphs), and SwiGLU scratch released after capture (+131k KV tokens).

Note: the best single-stream result during the work was 443.9 tok/s, on an earlier build that was not shipped. The report lists every best-run figure with its run.
