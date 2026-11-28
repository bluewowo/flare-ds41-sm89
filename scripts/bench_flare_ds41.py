#!/usr/bin/env python3
"""Sanity, Vision, and reference decode/prefill benchmark suite for Flare DS4.1 on 8x SM89.

Measures:
  1. /health, /v1/models, greedy math (17*23=391), and MoonViT image understanding.
  2. Unique-prompt decode throughput at C1, C4, C8, C16, C32 plus Prometheus
     step latency (ms/step) and DSpark speculative acceptance length.
  3. Coding decode workload (C1 at 512 and 2048 tokens).
  4. Cold prefill throughput ladder at 8k, 16k, 32k, 64k, 128k tokens.
"""
import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import uuid
import zlib


def http_json(base_url, path, payload=None, timeout=600):
    url = base_url.rstrip("/") + path
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(base_url, path, timeout=30):
    url = base_url.rstrip("/") + path
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def parse_prom_metrics(base_url):
    try:
        text = http_text(base_url, "/metrics", timeout=10)
    except Exception:
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 2:
            key = parts[0]
            try:
                out[key] = float(parts[1])
            except ValueError:
                pass
    return out


def make_test_png_b64():
    """Create a 64x64 solid red PNG (valid Vision test image) with stdlib only."""
    w, h = 64, 64
    raw = b"".join(b"\x00" + (b"\xff\x00\x00" * w) for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def stream_chat(base_url, payload, timeout=600):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt and t_first is None:
                    t_first = time.perf_counter()
                if txt:
                    chunks.append(txt)
    t_end = time.perf_counter()
    return {
        "text": "".join(chunks),
        "usage": usage or {},
        "ttft_s": (t_first - t_start) if t_first is not None else (t_end - t_start),
        "total_s": t_end - t_start,
        "t_start": t_start,
        "t_first": t_first or t_end,
        "t_end": t_end,
    }


def make_unique_filler(approx_tokens, seed_tag):
    """Generate unique non-compressible natural text of roughly approx_tokens."""
    vocab = [
        "kernel", "matrix", "vector", "cache", "socket", "fabric", "tensor", "router",
        "expert", "stream", "buffer", "signal", "packet", "stride", "memory", "thread",
        "offset", "window", "prefix", "latent", "weight", "scalar", "gather", "reduce",
        "switch", "bridge", "pipeline", "barrier", "cluster", "register", "segment", "channel",
    ]
    words = [f"Unique run {seed_tag}."]
    h = hash(seed_tag) & 0xFFFFFFFF
    n_words = max(16, int(approx_tokens / 1.35))
    for i in range(n_words):
        h = (h * 1664525 + 1013904223) & 0xFFFFFFFF
        w = vocab[(h >> 16) & 31]
        if i % 11 == 0:
            words.append(f"{w}-{i % 997}.")
        else:
            words.append(w)
    return " ".join(words)


def run_sanity(base_url, model):
    print("\n=== 1. SANITY & VISION CHECKS ===", flush=True)
    health = http_text(base_url, "/health")
    models = http_json(base_url, "/v1/models")
    print(f"  /health: {health.strip()[:120]}")
    print(f"  /v1/models: {[m['id'] for m in models.get('data', [])]}")

    # Greedy math
    r = http_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
        },
    )
    msg = r["choices"][0]["message"]
    content = (msg.get("content") or "") + " | reasoning: " + (msg.get("reasoning_content") or "")[:80]
    print(f"  Math (17*23): {content.strip()}")
    assert "391" in (msg.get("content") or "") + (msg.get("reasoning_content") or ""), f"Bad math output: {msg}"

    # Vision check (64x64 solid red PNG)
    b64 = make_test_png_b64()
    rv = http_json(
        base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What single color is this solid image? Reply in one word."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        },
    )
    vmsg = rv["choices"][0]["message"]
    vtext = ((vmsg.get("content") or "") + " " + (vmsg.get("reasoning_content") or "")).strip()
    print(f"  Vision (red 64x64 PNG): {vtext[:160]}")
    assert "red" in vtext.lower(), f"Vision did not recognize red: {vtext}"
    print("  Sanity + Vision: PASS", flush=True)


def run_decode_sweep(base_url, model, concurrencies=(1, 4, 8, 16, 32), max_tokens=256):
    print(f"\n=== 2. UNIQUE-PROMPT DECODE BENCHMARK (max_tokens={max_tokens}) ===", flush=True)
    stream_chat(
        base_url,
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": f"Warmup {uuid.uuid4().hex}: count from 1 to 20."}],
        },
    )

    results = {}
    for c in concurrencies:
        nonce = uuid.uuid4().hex[:8]
        prompts = [
            f"Run {nonce}-{i}: Write a detailed technical essay explaining how PCIe Gen4 peer-to-peer DMA, "
            f"NUMA memory affinity, and tensor-parallel synchronization work on dual-socket servers. "
            f"Focus especially on case #{i} with thorough step-by-step analysis and concrete numbers."
            for i in range(c)
        ]
        m0 = parse_prom_metrics(base_url)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(
                    stream_chat,
                    base_url,
                    {
                        "model": model,
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "max_tokens": max_tokens,
                        "seed": 100 + i,
                        "messages": [{"role": "user", "content": p}],
                    },
                )
                for i, p in enumerate(prompts)
            ]
            outs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        m1 = parse_prom_metrics(base_url)

        comp_tokens = sum(o["usage"].get("completion_tokens", 0) for o in outs)
        mean_ttft = sum(o["ttft_s"] for o in outs) / len(outs)
        decode_s = max(1e-6, wall_s - mean_ttft)
        agg_tok_s = comp_tokens / decode_s
        wall_tok_s = comp_tokens / wall_s

        rounds_delta = sum(v for k, v in m1.items() if "speculative_rounds_total" in k) - sum(
            v for k, v in m0.items() if "speculative_rounds_total" in k
        )
        gpu_ns_delta = sum(v for k, v in m1.items() if "speculative_gpu_nanoseconds_total" in k) - sum(
            v for k, v in m0.items() if "speculative_gpu_nanoseconds_total" in k
        )
        ms_step = (gpu_ns_delta / 1e6 / rounds_delta) if rounds_delta > 0 else 0.0
        tok_per_round = (comp_tokens / (rounds_delta * c)) if rounds_delta > 0 else 0.0

        results[f"C{c}"] = {
            "comp_tokens": comp_tokens,
            "wall_s": round(wall_s, 3),
            "mean_ttft_ms": round(mean_ttft * 1e3, 1),
            "agg_decode_tok_s": round(agg_tok_s, 1),
            "wall_tok_s": round(wall_tok_s, 1),
            "ms_per_step": round(ms_step, 3),
            "tok_per_round_per_stream": round(tok_per_round, 2),
        }
        print(
            f"  C={c:2d}: agg_decode={agg_tok_s:7.1f} tok/s (wall={wall_tok_s:7.1f}) | "
            f"tokens={comp_tokens:5d} ttft={mean_ttft*1e3:6.1f}ms | "
            f"ms/step={ms_step:5.2f} tok/round/req={tok_per_round:4.2f}",
            flush=True,
        )
    return results


def run_coding_c1(base_url, model, max_tokens=512):
    print(f"\n=== 3. CODING C1 BENCHMARK (Tetris HTML/JS, max_tokens={max_tokens}) ===", flush=True)
    nonce = uuid.uuid4().hex[:8]
    m0 = parse_prom_metrics(base_url)
    out = stream_chat(
        base_url,
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": f"[id={nonce}] Write a complete, clean, single-file HTML5 + Canvas + JavaScript Tetris game with SRS rotation, ghost piece, hold queue, bag randomizer, and score levels.",
                }
            ],
        },
    )
    m1 = parse_prom_metrics(base_url)
    toks = out["usage"].get("completion_tokens", 0)
    decode_s = max(1e-6, out["total_s"] - out["ttft_s"])
    tps = toks / decode_s
    rounds_delta = sum(v for k, v in m1.items() if "speculative_rounds_total" in k) - sum(
        v for k, v in m0.items() if "speculative_rounds_total" in k
    )
    gpu_ns_delta = sum(v for k, v in m1.items() if "speculative_gpu_nanoseconds_total" in k) - sum(
        v for k, v in m0.items() if "speculative_gpu_nanoseconds_total" in k
    )
    ms_step = (gpu_ns_delta / 1e6 / rounds_delta) if rounds_delta > 0 else 0.0
    print(
        f"  Coding C1: {tps:6.1f} tok/s ({toks} tok in {decode_s:.2f}s, "
        f"ttft={out['ttft_s']*1e3:.1f}ms, ms/step={ms_step:.2f})",
        flush=True,
    )
    return {"tok_s": round(tps, 1), "tokens": toks, "ms_per_step": round(ms_step, 3)}


def run_prefill_ladder(base_url, model, lengths=(8192, 16384, 32768, 65536, 131072)):
    print("\n=== 4. COLD PREFILL LADDER ===", flush=True)
    results = {}
    for target in lengths:
        nonce = uuid.uuid4().hex[:8]
        filler = make_unique_filler(target, f"pf-{target}-{nonce}")
        out = stream_chat(
            base_url,
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": filler + "\nReply with OK."}],
            },
            timeout=600,
        )
        ptoks = out["usage"].get("prompt_tokens", target)
        ttft_s = max(1e-6, out["ttft_s"])
        tps = ptoks / ttft_s
        results[f"P{target//1024}k"] = {"prompt_tokens": ptoks, "ttft_s": round(ttft_s, 3), "tok_s": round(tps, 1)}
        print(f"  Prefill ~{target//1024:3d}k (actual={ptoks:6d} tok): ttft={ttft_s:6.3f}s -> {tps:8.1f} tok/s", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description="Sanity, Vision, decode, and cold prefill benchmark for Flare DS4.1 SM89.")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible Flare base URL")
    ap.add_argument("--model", default="auto", help="Model ID (default: auto-detect from /v1/models)")
    ap.add_argument("--skip-prefill", action="store_true", help="Skip the 8k-128k cold prefill ladder")
    ap.add_argument("--max-prefill-k", type=int, default=128, help="Max prefill length in Ki-tokens (default: 128)")
    ap.add_argument("--output", default="", help="Optional path to write JSON benchmark summary")
    args = ap.parse_args()

    model = args.model
    if model == "auto":
        models = http_json(args.url, "/v1/models")
        ids = [m["id"] for m in models.get("data", [])]
        assert ids, f"No models returned by /v1/models: {models}"
        model = ids[0]
        print(f"Auto-selected model id: {model}", flush=True)

    run_sanity(args.url, model)
    dec = run_decode_sweep(args.url, model)
    cod = run_coding_c1(args.url, model, max_tokens=512)
    cod2k = run_coding_c1(args.url, model, max_tokens=2048)
    pf = {}
    if not args.skip_prefill:
        lens = tuple(k * 1024 for k in (8, 16, 32, 64, 128) if k <= args.max_prefill_k)
        pf = run_prefill_ladder(args.url, model, lengths=lens)

    summary = {"model": model, "decode": dec, "coding_c1": cod, "coding_c1_2048": cod2k, "prefill": pf}
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
