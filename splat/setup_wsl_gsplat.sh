#!/usr/bin/env bash
# One-time setup of gsplat 1.5.3 (Gaussian splatting trainer) inside WSL Ubuntu 22.04.
# Run from Windows:   wsl -d Ubuntu -- bash /mnt/c/Colmap/belltower_proj/splat/setup_wsl_gsplat.sh
# It asks for your Ubuntu sudo password once (apt installs). Takes ~15-25 min, ~8 GB disk.
set -euo pipefail

echo "== apt packages + CUDA toolkit 12.4 (toolkit only; never a Linux driver inside WSL)"
# This WSL has no IPv6 route and flaky first IPv4 connects: force IPv4, retry, and fail if the index refresh fails
# (a silently stale index makes every later download 404).
printf 'Acquire::ForceIPv4 "true";\nAcquire::Retries "5";\nAcquire::http::Timeout "30";\n' | sudo tee /etc/apt/apt.conf.d/99gsplat-net >/dev/null
for i in 1 2 3; do sudo apt-get update --error-on=any && break; echo "apt index refresh failed (try $i), retrying in 10 s"; sleep 10; [ "$i" = 3 ] && exit 1; done
sudo apt-get install -y --fix-missing python3.10-venv python3-dev build-essential git wget ffmpeg
if [ ! -d /usr/local/cuda-12.4 ]; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
  sudo dpkg -i /tmp/cuda-keyring.deb
  sudo apt-get update
  sudo apt-get install -y cuda-toolkit-12-4
fi

export CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4

echo "== Python venv ~/gs with torch 2.4.1+cu124 and gsplat 1.5.3"
[ -d ~/gs ] || python3 -m venv ~/gs
. ~/gs/bin/activate
pip install -U pip wheel "setuptools>=69"  # jammy's setuptools 59 reads PEP 621 git deps as "UNKNOWN 0.0.0"
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install ninja "numpy<2" jaxtyping rich
pip install "gsplat==1.5.3+pt24cu124" --index-url https://docs.gsplat.studio/whl
[ -d ~/gsplat ] || git clone --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git ~/gsplat
cd ~/gsplat/examples
pip install -r requirements.txt --no-build-isolation

echo "== check"
python -c "import torch, gsplat; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('gsplat', gsplat.__version__)"
echo "SETUP OK"
