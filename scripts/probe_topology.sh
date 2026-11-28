#!/usr/bin/env bash
# Read-only GPU PCIe / NUMA / P2P topology probe for 8x SM89 (RTX 4090 D) hosts.
#
# Prints `nvidia-smi topo -m`, per-GPU NUMA affinity and BAR1 aperture sizes,
# checks CUDA P2P accessibility across all GPU pairs, and (optionally with
# `--p2p-bw`) measures directed P2P copy bandwidth so you can choose optimal
# B12X_PCIE_DMA_SOCKET_RINGS, B12X_PCIE_DMA_TWIN_PAIRS, and
# B12X_PCIE_DMA_RING_ORDER values for your chassis.
#
# Usage:
#   ./scripts/probe_topology.sh
#   ./scripts/probe_topology.sh --p2p-bw
set -euo pipefail

RUN_BW=0
if [[ "${1:-}" == "--p2p-bw" ]]; then
    RUN_BW=1
elif [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    sed -n '1,13p' "$0"
    exit 0
fi

echo "=== 1. GPU Inventory & PCIe Link Status ==="
nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,pcie.link.gen.current,pcie.link.width.current,power.limit --format=csv

echo ""
echo "=== 2. GPU Topology Matrix (nvidia-smi topo -m) ==="
nvidia-smi topo -m

echo ""
echo "=== 3. Per-GPU NUMA Node & BAR1 Aperture ==="
python3 - <<'PY'
import pathlib, subprocess

out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
    text=True,
)
by_numa = {}
for line in out.strip().splitlines():
    idx_s, bus = [x.strip() for x in line.split(",")]
    idx = int(idx_s)
    # Normalize 00000000:01:00.0 -> 0000:01:00.0 for sysfs
    parts = bus.lower().split(":")
    sys_bdf = f"{parts[0][-4:]}:{parts[1]}:{parts[2]}"
    numa_path = pathlib.Path(f"/sys/bus/pci/devices/{sys_bdf}/numa_node")
    numa = numa_path.read_text().strip() if numa_path.exists() else "?"
    by_numa.setdefault(numa, []).append(idx)
    print(f"  GPU {idx}: BDF={sys_bdf}  NUMA={numa}")

print("\nNUMA groupings:")
for numa, gpus in sorted(by_numa.items()):
    print(f"  NUMA {numa}: GPUs {gpus}")

groups = [gpus for _, gpus in sorted(by_numa.items())]
if len(groups) == 2 and len(groups[0]) == 4 and len(groups[1]) == 4:
    s0, s1 = groups[0], groups[1]
    print("\nDetected dual-socket 4+4 layout!")
    print(f"  Suggested B12X_PCIE_DMA_SOCKET_RINGS=\"{','.join(map(str, s0))};{','.join(map(str, s1))}\"")
    print(f"  Starting  B12X_PCIE_DMA_TWIN_PAIRS=\"{','.join(f'{a}:{b}' for a, b in zip(s0, s1))}\"")
    print(f"  Starting  B12X_PCIE_DMA_RING_ORDER=\"{','.join(map(str, s0 + s1))}\"")
    print("  Tip: Run with --p2p-bw to spot any slower cross-socket edges and reorder")
    print("       twin pairs / ring crossings onto your fastest full-rate links.")
elif len(groups) == 1 and len(groups[0]) == 8:
    print("\nDetected single-socket 8-GPU layout!")
    print("  Tip: Try B12X_PCIE_DMA_HIER4X2=0 (flat 1D ring) if all 8 GPUs share one root/switch fabric.")
PY

echo ""
echo "=== 4. BAR1 Memory Totals ==="
nvidia-smi -q -d MEMORY | grep -E "^GPU |BAR1 Memory Usage" -A 3 | grep -E "^GPU |Total" || true

echo ""
echo "=== 5. CUDA P2P Accessibility Matrix ==="
python3 - "$RUN_BW" <<'PY'
import sys

run_bw = sys.argv[1] == "1"
try:
    import torch
except ImportError:
    print("  PyTorch not installed in this Python environment; skipping CUDA P2P check.")
    print("  Run inside the container venv (or install torch) to verify 56/56 P2P and measure bandwidth.")
    raise SystemExit(0)

n = torch.cuda.device_count()
print(f"  Visible CUDA devices: {n}")
if n < 2:
    raise SystemExit(0)

p2p_ok = 0
total_pairs = n * (n - 1)
header = "      " + " ".join(f"G{j:<3d}" for j in range(n))
print(header)
for i in range(n):
    row = [f"G{i:<2d} |"]
    for j in range(n):
        if i == j:
            row.append(" -  ")
        else:
            ok = bool(torch.cuda.can_device_access_peer(i, j))
            p2p_ok += int(ok)
            row.append(" OK " if ok else " NO ")
    print("  " + " ".join(row))

print(f"\n  Directed P2P paths enabled: {p2p_ok} / {total_pairs}")
if p2p_ok < total_pairs:
    print("  WARNING: Not all GPU pairs support direct P2P!")
    print("  On consumer Ada Lovelace (SM89) GPUs, stock GeForce drivers disable P2P.")
    print("  Install a P2P-enabled Ada open kernel module (e.g. gpu-unlock-ada),")
    print("  ensure Above 4G Decoding + Resizable BAR are enabled in BIOS, and")
    print("  disable PCIe ACS (see ./scripts/tune_pcie_host.sh).")

if run_bw and p2p_ok > 0:
    print("\n=== 6. Directed P2P Unidirectional Copy Bandwidth (GB/s, 64 MiB buffer) ===")
    nbytes = 64 * 1024 * 1024
    bufs = [torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{i}") for i in range(n)]
    torch.cuda.synchronize()
    print("      " + " ".join(f" G{j:<5d}" for j in range(n)))
    for i in range(n):
        row = [f"G{i:<2d} |"]
        with torch.cuda.device(i):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for j in range(n):
                if i == j:
                    row.append("   -   ")
                    continue
                if not torch.cuda.can_device_access_peer(i, j):
                    row.append("  N/A  ")
                    continue
                for _ in range(3):
                    bufs[j].copy_(bufs[i], non_blocking=True)
                torch.cuda.synchronize(i)
                ev0.record()
                iters = 20
                for _ in range(iters):
                    bufs[j].copy_(bufs[i], non_blocking=True)
                ev1.record()
                torch.cuda.synchronize(i)
                ms = ev0.elapsed_time(ev1) / iters
                gbps = (nbytes / 1e9) / (ms / 1e3)
                row.append(f"{gbps:6.2f} ")
        print("  " + " ".join(row))
    print("\n  Tip: Look for asymmetric cross-socket edges (e.g. half-rate xGMI/UPI links).")
    print("       Assign B12X_PCIE_DMA_TWIN_PAIRS and the two cross-socket edges of")
    print("       B12X_PCIE_DMA_RING_ORDER strictly to your highest-bandwidth links.")
PY
