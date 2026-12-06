#!/usr/bin/env bash
# Installs Nsight Systems (nsys) and Nsight Compute (ncu) matching the CUDA toolkit.
# Package names follow NVIDIA's apt repository (cuda-nsight-systems-X-Y, cuda-nsight-compute-X-Y);
# if they differ, the script lists what the repository offers.
set -uo pipefail
export PATH=/usr/local/cuda/bin:$PATH
V=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+' | tr . -)
if ! grep -rqs "developer.download.nvidia.com/compute/cuda/repos" /etc/apt/sources.list.d/; then
  . /etc/os-release
  wget -q "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/k.deb
  dpkg -i /tmp/k.deb > /dev/null
fi
apt-get update -qq > /dev/null 2>&1
if apt-get install -y -qq --no-install-recommends "cuda-nsight-systems-$V" "cuda-nsight-compute-$V" > /tmp/prof.log 2>&1; then
  echo "installed cuda-nsight-systems-$V and cuda-nsight-compute-$V"
else
  echo "install failed; available packages:"
  apt-cache search --names-only 'nsight' | head -20
  tail -5 /tmp/prof.log
fi
for t in nsys ncu; do
  p=$(command -v $t || ls /usr/local/cuda/bin/$t /opt/nvidia/nsight-*/*/$t /opt/nvidia/nsight-*/$t /opt/nvidia/nsight-*/bin/$t 2>/dev/null | head -1)
  echo "$t: ${p:-NOT FOUND}"
done
