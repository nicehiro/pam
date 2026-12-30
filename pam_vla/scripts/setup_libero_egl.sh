#!/usr/bin/env bash
# Local EGL provider for compute-only containers on the H20 cluster.
set -euo pipefail
cd "$(dirname "$0")/.."

version=560.35.03
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)
if [[ "$driver" != "$version" || $(uname -m) != x86_64 ]]; then
    echo "This fallback requires NVIDIA $version on x86_64. Use the host graphics libraries for driver $driver." >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    echo 'Run uv sync first.' >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
url=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
curl -fsSL --retry 3 "$url/libnvidia-gl-560_${version}-0ubuntu1_amd64.deb" -o "$work/gl.deb"
echo "978c830b70f1825f4018d7328ce7d86a187821160053eebae7ee971903f9ce0b  $work/gl.deb" | sha256sum -c -
dpkg-deb -x "$work/gl.deb" "$work/pkg"

dest=".venv/nvidia-egl/$version"
mkdir -p "$dest"
cp -a "$work/pkg/usr/lib/x86_64-linux-gnu/"{libEGL_nvidia.so.*,libnvidia-eglcore.so.*,libnvidia-glsi.so.*} "$dest/"
cp "$work/pkg/usr/share/glvnd/egl_vendor.d/10_nvidia.json" "$dest/"
