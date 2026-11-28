# Attribution & Upstream Licenses

This reproducibility package builds directly on the open-source Flare, Hyperflare,
FlashInfer (`b12x`), CUTLASS / CuTe-DSL, and DeepSeek ecosystems. All scripts,
configuration templates, and documentation in this repository are licensed under
the [Apache License 2.0](LICENSE). Upstream repositories, third-party libraries,
and model weights remain subject to their respective licenses and `NOTICE` files.

## Upstream Software & Forks

| Component | Upstream Repository | License |
|---|---|---|
| **NVIDIA Hyperflare** (Ignition, Helios, Heliopause, Flare CLI) | [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) | Apache-2.0 (see upstream `LICENSE`, `NOTICE`, and `helios/licenses/PyTorch.txt`) |
| **Local Inference Lab — Flare Recipes** (DeepSeek-V4.1-Flash recipe & b12x model components) | [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes) | Apache-2.0 (DeepSeek recipe assets under MIT — see upstream `LICENSE` & `NOTICE`) |
| **Local Inference Lab — FlashInfer / b12x** (CuTe-DSL kernels & PCIe collectives) | [`local-inference-lab/flashinfer`](https://github.com/local-inference-lab/flashinfer) (derived from [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer)) | Apache-2.0 (plus component licenses in upstream `LICENSE` & `NOTICE`) |

## Model Weights

- **DeepSeek-V4.1-Flash-1017** — [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) by DeepSeek AI. Downloaded separately by the user directly from Hugging Face and subject to DeepSeek's upstream model license.

## Credits & Acknowledgments

- **Local Inference Lab** for Flare, `hyperflare-recipes`, `b12x`, and the DeepSeek-V4.1-Flash reference architecture and recipes.
- **NVIDIA Hyperflare** team for Ignition, Helios, Heliopause, and the native Rust Flare runtime.
- **FlashInfer** and **`b12x`** maintainers for the CuTe-DSL kernel infrastructure and PCIe collective foundations.
- **NVIDIA CUTLASS / CuTe-DSL** for the Python-authored PTX/SASS kernel generation framework powering the SM89 kernels.
- **DeepSeek AI** for releasing `deepseek-ai/DeepSeek-V4.1-Flash-1017`.
- **`gpu-unlock-ada`** contributors for enabling direct PCIe peer-to-peer (P2P) access on Ada Lovelace (`SM89`) GPUs via NVIDIA's open GPU kernel modules.
- **Gemini 4 Neon** for kernel engineering, dual-socket PCIe collective optimization, and automated verification support throughout the SM89 port.
