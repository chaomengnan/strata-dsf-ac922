#!/bin/bash
# AC922 / Strata-dsv41 platform audit (spec §2 Phase 0 + Milestone 1/6 evidence).
# Prints one report to stdout; run it with the service up (it reads the engine's last startup log too).
set -u
S=${S:-/home/cloud/nvme/strata-dsf-latest}
KEY=${KEY:-aa45ea6c6220585b12f4133cf705fbae1b9038e9a7cd107d}
cd "$S" || exit 1

echo "==================== AC922 audit $(date -Is) ===================="
echo "--- 1. platform"
uname -m; echo "PAGESIZE $(getconf PAGESIZE)"
gcc --version 2>/dev/null | head -1 || g++ --version | head -1
/usr/local/cuda/bin/nvcc --version | tail -2
echo "--- 2. GPUs (index / name / VRAM / compute cap / NUMA node / PCI)"
nvidia-smi --query-gpu=index,name,memory.total,compute_cap,pci.bus_id --format=csv,noheader | while IFS=, read -r i n m c p; do
  p=$(echo "$p" | tr -d ' ')
  # nvidia-smi: 00000004:04:00.0 ; sysfs: 0004:04:00.0
  dom=$(echo "$p" | cut -d: -f1); rest=$(echo "$p" | cut -d: -f2-)
  sysp=$(printf "%04x:%s" "$((16#$dom))" "$rest")
  node="-"
  if [ -r "/sys/bus/pci/devices/$sysp/numa_node" ]; then node=$(cat "/sys/bus/pci/devices/$sysp/numa_node"); fi
  echo "  gpu$i $n $m cap=$c pci=$p ($sysp) numa=$node"
done
echo "--- 3. topology"
nvidia-smi topo -m | sed -n '2,12p'
echo "--- 4. NVLink links (per GPU: active links and their speed)"
nvidia-smi nvlink -s | sed -n '1,40p'
echo "--- 5. peer access (canAccessPeer; enable result for the pairs that report yes)"
cat > /tmp/ac922_peer.cu <<'EOF'
#include <cstdio>
#include <cuda_runtime.h>
int main() {
    int n = 0; cudaGetDeviceCount(&n);
    for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
        if (a == b) continue;
        int can = 0; cudaDeviceCanAccessPeer(&can, a, b);
        if (!can) continue;
        cudaSetDevice(a);
        cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        printf("  %d->%d can=1 enable=%s\n", a, b, e == cudaSuccess ? "ok" : cudaGetErrorString(e));
        if (e == cudaSuccess) cudaDeviceDisablePeerAccess(b); else cudaGetLastError();
    }
    return 0;
}
EOF
/usr/local/cuda/bin/nvcc -o /tmp/ac922_peer /tmp/ac922_peer.cu 2>/dev/null && /tmp/ac922_peer || echo "  (probe failed to build)"
echo "--- 6. sm_70 images in the engine binary"
/usr/local/cuda/bin/cuobjdump --list-elf build-dsv41/strata-dsv41 2>/dev/null | grep -c sm_70 | sed 's/^/  sm_70 cubins: /'
echo "--- 7. host memory (the 64 GB red line: resident <= 48 GiB, pinned <= 12 GiB)"
free -g | sed -n '1,3p'
grep -E 'MemAvailable|Dirty|Writeback' /proc/meminfo | sed 's/^/  /'
echo "--- 8. the engine's last startup summary (VRAM per GPU, RAM store, experts)"
grep -aE '^ds4: (CUDA[0-9]|RAM store|the CPU lane|the experts VRAM|tensor parallel)' strata-dsv41.log | tail -12 | sed 's/^/  /'
echo "--- 9. live service"
curl -s -o /dev/null -w '  /v1/models %{http_code}\n' -H "Authorization: Bearer $KEY" http://127.0.0.1:8080/v1/models
echo "--- 10. engine paths (enabled/fallback state as the log reports them)"
grep -aE '^exl3: CUDA|^ds4: (prompt path|the one-GPU|mmap|slots)' strata-dsv41.log | tail -8 | sed 's/^/  /'
echo "==================== end ===================="
