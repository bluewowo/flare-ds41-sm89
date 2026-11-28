#!/usr/bin/env bash
# Generic, reversible Linux PCIe tuning helper for multi-GPU SM89 (Ada Lovelace) hosts.
#
# Dynamically discovers NVIDIA GPU endpoints and their upstream PCIe bridges/root
# ports via sysfs + lspci (no hardcoded bus addresses).
#
# WARNING:
#   Disabling PCIe ACS (Access Control Services) relaxes IOMMU peer-to-peer
#   isolation so GPUs can transfer directly without bouncing through the CPU
#   IOMMU. Only run `apply` on a dedicated, single-tenant compute host where you
#   accept that security model. Always test with `--dry-run` first!
#
# Usage:
#   ./scripts/tune_pcie_host.sh status
#   sudo ./scripts/tune_pcie_host.sh apply --dry-run
#   sudo ./scripts/tune_pcie_host.sh apply
#   sudo ./scripts/tune_pcie_host.sh rollback [--dry-run]
set -euo pipefail

ACTION="${1:-status}"
shift || true

DRY_RUN=0
WRITE_MODPROBE=0
BACKUP_FILE="${BACKUP_FILE:-/var/tmp/flare-pcie-acs-backup.tsv}"
MODPROBE_FILE="/etc/modprobe.d/99-flare-pcie-p2p.conf"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        --write-modprobe)
            WRITE_MODPROBE=1
            shift
            ;;
        -h|--help)
            sed -n '1,18p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "ERROR: Required tool not found: $1 (install pciutils)" >&2
        exit 1
    fi
}

require_cmd lspci
require_cmd setpci

# Discover NVIDIA VGA (0300) and 3D controller (0302) PCIe addresses
discover_gpus() {
    lspci -Dn -d 10de: | awk '$2 ~ /^(0300|0302):/ {print $1}' | sort
}

# Walk sysfs ancestors of each GPU to find upstream bridges/root ports with ECAP_ACS
discover_acs_bridges() {
    local gpu dir bdf
    declare -A seen=()
    for gpu in "$@"; do
        dir="$(readlink -f "/sys/bus/pci/devices/$gpu")"
        while [[ -n "$dir" && "$dir" != "/" ]]; do
            dir="$(dirname "$dir")"
            bdf="$(basename "$dir")"
            if [[ "$bdf" =~ ^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$ ]]; then
                if [[ -z "${seen[$bdf]:-}" ]]; then
                    if setpci -s "$bdf" ECAP_ACS+0x6.w >/dev/null 2>&1; then
                        seen["$bdf"]=1
                        echo "$bdf"
                    fi
                fi
            fi
        done
    done | sort -u
}

mapfile -t GPU_BDFS < <(discover_gpus)
if [[ "${#GPU_BDFS[@]}" -eq 0 ]]; then
    echo "ERROR: No NVIDIA GPUs found via lspci -Dn -d 10de:" >&2
    exit 1
fi
mapfile -t ACS_BRIDGES < <(discover_acs_bridges "${GPU_BDFS[@]}")

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[dry-run] $*"
    else
        "$@"
    fi
}

show_status() {
    echo "=== Discovered NVIDIA GPUs (${#GPU_BDFS[@]}) ==="
    for bdf in "${GPU_BDFS[@]}"; do
        local numa devctl mrrs_nibble mrrs_str
        numa="$(cat "/sys/bus/pci/devices/$bdf/numa_node" 2>/dev/null || echo "?")"
        devctl="$(setpci -s "$bdf" CAP_EXP+0x8.w 2>/dev/null || echo "????")"
        mrrs_nibble=$(( (0x${devctl} >> 12) & 0x7 ))
        case "$mrrs_nibble" in
            0) mrrs_str="128B" ;;
            1) mrrs_str="256B" ;;
            2) mrrs_str="512B" ;;
            3) mrrs_str="1024B" ;;
            4) mrrs_str="2048B" ;;
            5) mrrs_str="4096B" ;;
            *) mrrs_str="unknown($mrrs_nibble)" ;;
        esac
        printf "  GPU %s  NUMA=%s  DevCtl=0x%s  MaxReadReq=%s\n" "$bdf" "$numa" "$devctl" "$mrrs_str"
    done

    echo ""
    echo "=== Upstream Bridges/Root Ports with PCIe ACS (${#ACS_BRIDGES[@]}) ==="
    if [[ "${#ACS_BRIDGES[@]}" -eq 0 ]]; then
        echo "  (none exposing ECAP_ACS; note root privileges may be needed to read extended config space)"
    else
        for bdf in "${ACS_BRIDGES[@]}"; do
            local acs desc
            acs="$(setpci -s "$bdf" ECAP_ACS+0x6.w 2>/dev/null || echo "????")"
            desc="$(lspci -s "$bdf" | cut -d' ' -f2-)"
            printf "  Bridge %s  ACS_CTL=0x%s  (%s)\n" "$bdf" "$acs" "$desc"
        done
    fi

    echo ""
    echo "=== NVIDIA Kernel Module Parameters (/proc/driver/nvidia/params) ==="
    if [[ -r /proc/driver/nvidia/params ]]; then
        grep -iE "RelaxedOrdering|ResizableBar|RegistryDwords|EnableGpuFirmware|PreserveVideoMemory" /proc/driver/nvidia/params || true
    else
        echo "  /proc/driver/nvidia/params not readable"
    fi

    echo ""
    echo "=== nvidia-smi Summary ==="
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv
    else
        echo "  nvidia-smi not found"
    fi
}

apply_tuning() {
    if [[ "$DRY_RUN" -eq 0 && "$(id -u)" -ne 0 ]]; then
        echo "ERROR: 'apply' requires root privileges (use sudo, or pass --dry-run to inspect)." >&2
        exit 1
    fi

    if [[ "$DRY_RUN" -eq 0 && ! -f "$BACKUP_FILE" ]]; then
        : >"$BACKUP_FILE"
        for bdf in "${ACS_BRIDGES[@]}"; do
            printf "ACS\t%s\t%s\n" "$bdf" "$(setpci -s "$bdf" ECAP_ACS+0x6.w)" >>"$BACKUP_FILE"
        done
        for bdf in "${GPU_BDFS[@]}"; do
            printf "DEVCTL\t%s\t%s\n" "$bdf" "$(setpci -s "$bdf" CAP_EXP+0x8.w)" >>"$BACKUP_FILE"
        done
        echo "Saved original PCIe register values to $BACKUP_FILE"
    fi

    echo "=== Disabling PCIe ACS on ${#ACS_BRIDGES[@]} upstream GPU bridges ==="
    for bdf in "${ACS_BRIDGES[@]}"; do
        run_cmd setpci -s "$bdf" ECAP_ACS+0x6.w=0000
    done

    echo "=== Setting MaxReadReq=4096B (CAP_EXP+0x8.w=5000:7000) on ${#GPU_BDFS[@]} NVIDIA GPUs ==="
    for bdf in "${GPU_BDFS[@]}"; do
        run_cmd setpci -s "$bdf" CAP_EXP+0x8.w=5000:7000
    done

    if [[ "$WRITE_MODPROBE" -eq 1 ]]; then
        echo "=== Writing $MODPROBE_FILE (takes effect after next driver reload or reboot) ==="
        if [[ "$DRY_RUN" -eq 1 ]]; then
            echo "[dry-run] write $MODPROBE_FILE:"
            echo "  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1 NVreg_EnableResizableBar=1"
        else
            cat >"$MODPROBE_FILE" <<'EOF'
# Enable PCIe Relaxed Ordering and Resizable BAR for high-throughput multi-GPU P2P
options nvidia NVreg_EnablePCIERelaxedOrderingMode=1 NVreg_EnableResizableBar=1
EOF
            echo "Wrote $MODPROBE_FILE. Reload the NVIDIA kernel modules (or reboot) to activate."
        fi
    else
        echo ""
        echo "NOTE: Relaxed Ordering & Resizable BAR are NVIDIA kernel module options."
        echo "Check /proc/driver/nvidia/params above. If not already enabled, add:"
        echo "  options nvidia NVreg_EnablePCIERelaxedOrderingMode=1 NVreg_EnableResizableBar=1"
        echo "to $MODPROBE_FILE (or rerun with --write-modprobe) and reboot/reload the driver."
        echo "Also set NCCL_P2P_LEVEL=SYS in your container environment or /etc/nccl.conf."
    fi
}

rollback_tuning() {
    if [[ "$DRY_RUN" -eq 0 && "$(id -u)" -ne 0 ]]; then
        echo "ERROR: 'rollback' requires root privileges (use sudo, or pass --dry-run)." >&2
        exit 1
    fi

    if [[ -f "$BACKUP_FILE" ]]; then
        echo "=== Restoring original PCIe register values from $BACKUP_FILE ==="
        while IFS=$'\t' read -r kind bdf val; do
            case "$kind" in
                ACS)
                    run_cmd setpci -s "$bdf" "ECAP_ACS+0x6.w=$val"
                    ;;
                DEVCTL)
                    run_cmd setpci -s "$bdf" "CAP_EXP+0x8.w=$val"
                    ;;
            esac
        done <"$BACKUP_FILE"
    else
        echo "=== No backup file ($BACKUP_FILE); restoring conservative defaults (MRRS=512B) ==="
        for bdf in "${GPU_BDFS[@]}"; do
            run_cmd setpci -s "$bdf" CAP_EXP+0x8.w=2000:7000
        done
        echo "NOTE: Reboot to restore firmware-default ACS registers on all PCIe bridges."
    fi
}

case "$ACTION" in
    status)
        show_status
        ;;
    apply)
        apply_tuning
        [[ "$DRY_RUN" -eq 0 ]] && show_status
        ;;
    rollback)
        rollback_tuning
        [[ "$DRY_RUN" -eq 0 ]] && show_status
        ;;
    *)
        echo "Usage: $0 {status|apply|rollback} [--dry-run] [--write-modprobe]" >&2
        exit 2
        ;;
esac
