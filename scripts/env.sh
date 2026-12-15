# Shared environment for the LE-VAR scripts. SOURCED (never run) by scripts/setup.sh and every run script.
# It installs and downloads nothing: that is scripts/setup.sh.
#
#   - activates the server's Python: VENV (default /venv/main, the vast.ai image's env, if it exists; VENV=none keeps
#     the current python)
#   - PYTHONPATH = repo root;  HF_HOME = /workspace/.hf_home on servers with /workspace (CLIP, DINOv2, CLIPSeg cache)
#   - require_env: fail fast, with the fix, if setup has not been done
LEVAR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

_levar_venv="${VENV:-/venv/main}"
if [ "${_levar_venv}" != "none" ] && [ -f "${_levar_venv}/bin/activate" ] && [ "${VIRTUAL_ENV:-}" != "${_levar_venv}" ]; then
    case $- in *u*) _levar_u=1; set +u ;; *) _levar_u=0 ;; esac      # activate scripts may read unset variables
    # shellcheck disable=SC1091
    source "${_levar_venv}/bin/activate"
    [ "${_levar_u}" = "1" ] && set -u
fi
export PYTHONPATH="${LEVAR_ROOT}:${PYTHONPATH:-}"
if [ -z "${HF_HOME:-}" ] && [ -d /workspace ]; then
    export HF_HOME=/workspace/.hf_home
fi

# require_python: the packages the code imports + a GPU visible to torch
require_python() {
    local missing=()
    python3 -c "import torch, transformers, timm, pytz, cv2, PIL" 2>/dev/null || missing+=("python packages ($(command -v python3))")
    python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || missing+=("CUDA GPU visible to torch")
    _levar_report "${missing[@]+"${missing[@]}"}"
}

# require_weights [model]: Infinity + VAE for MODEL (2b | 8b; default $MODEL or 2b) and flan-t5-xl, in WEIGHTS_DIR
require_weights() {
    local model="${1:-${MODEL:-2b}}" weights="${WEIGHTS_DIR:-weights}" missing=()
    if [ "${model}" = "2b" ]; then
        [ -f "${weights}/infinity_2b_reg.pth" ] || missing+=("${weights}/infinity_2b_reg.pth")
        ls "${weights}"/infinity_vae_d32*reg*.pth >/dev/null 2>&1 || missing+=("${weights}/infinity_vae_d32*reg*.pth")
    else
        [ -d "${weights}/infinity_8b_weights" ] || missing+=("${weights}/infinity_8b_weights/")
        [ -f "${weights}/infinity_vae_d56_f8_14_patchify.pth" ] || missing+=("${weights}/infinity_vae_d56_f8_14_patchify.pth")
    fi
    { ls "${weights}"/flan-t5-xl/*.safetensors || ls "${weights}"/flan-t5-xl/*.bin; } >/dev/null 2>&1 \
        || missing+=("${weights}/flan-t5-xl/")
    MODEL="${model}" _levar_report "${missing[@]+"${missing[@]}"}"
}

# require_env [model]: both; run scripts call this before loading anything
require_env() {
    require_python && require_weights "$@"
}

_levar_report() {
    [ "$#" -eq 0 ] && return 0
    echo "[env] not set up:" >&2
    printf '        - %s\n' "$@" >&2
    echo "      fix: MODEL=${MODEL:-2b} bash scripts/setup.sh" >&2
    return 1
}
