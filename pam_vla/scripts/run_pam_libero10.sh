#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

venv="${VENV:-${VIRTUAL_ENV:-$PWD/.venv}}"
export PYTHONPATH="$PWD:$PWD/LIBERO:$PWD/calvin_env${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$venv/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
if [[ -d "$venv/nvidia-egl" ]]; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)
    provider="$venv/nvidia-egl/$driver"
    if [[ -f "$provider/10_nvidia.json" ]]; then
        export LD_LIBRARY_PATH="$provider:$LD_LIBRARY_PATH"
        export __EGL_VENDOR_LIBRARY_FILENAMES="$provider/10_nvidia.json"
    fi
fi
if [[ -f "$venv/libero/config.yaml" ]]; then
    export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$venv/libero}"
fi
if [[ -d /datasets/huggingface ]]; then
    export HF_HOME="${HF_HOME:-/datasets/huggingface}"
fi
if [[ -d /datasets/huggingface/hub ]]; then
    export HF_HUB_CACHE="${HF_HUB_CACHE:-/datasets/huggingface/hub}"
fi

exec "$venv/bin/python" "$PWD/flower/training_libero.py" --config-name pam_libero10_v22 "$@"
