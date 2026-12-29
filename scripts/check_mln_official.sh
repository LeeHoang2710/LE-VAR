#!/usr/bin/env bash
# Run the OFFICIAL MLN release (github.com/AmirMaEl/MLN, Switti, 512 px) on PIE-Bench cases on a
# Vast.ai GPU instance and compare it with the authors' numbers. MLN's code is not modified.
# Guide: docs/MLN_OFFICIAL_CHECK.md
#
#   bash scripts/check_mln_official.sh             # everything, 50 cases
#   bash scripts/check_mln_official.sh run report  # only some steps: code env weights data run report
#
# Settings (environment variables):
#   CASES=50                    number of cases, spread over the 10 edit types
#   VARIANTS=mln,paper,papergt,free4,free2,recon   see tools/check_mln_official.py
#   CASE_SET=clear              'even': do not replace unclear test cases (fair comparison with the README)
#   OUT=outputs/mln_official    results
#   WORK=external/mln_official  MLN code, its own Python env, weights
#   PIE_ROOT=data/PIE_Bench     taken from the cpam branch of this repo if missing
#   TORCH_VERSION, TORCHVISION_VERSION, TORCH_INDEX   for GPUs that PyTorch 2.5.1 does not support
# Finished downloads and edits are skipped, so an interrupted run can simply be restarted.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK="$(realpath -m "${WORK:-external/mln_official}")"; PIE_ROOT="${PIE_ROOT:-data/PIE_Bench}"
OUT="${OUT:-outputs/mln_official}"; CASES="${CASES:-50}"; CASE_SET="${CASE_SET:-clear}"; VARIANTS="${VARIANTS:-mln,paper,papergt,free4,free2,recon}"
MLN_COMMIT=3824c2121f20ddf68ce0292f2f53a09872bc0a06
CODE="$WORK/MLN"; ENV="$WORK/env"; W="$WORK/weights"; PY="$ENV/bin/python"
STEPS=" ${*:-code env weights data run report} "
for s in $STEPS; do case "$s" in code|env|weights|data|run|report) ;; *) echo "unknown step: $s" >&2; exit 1 ;; esac; done
want() { [[ "$STEPS" == *" $1 "* ]]; }
step() { printf '\n==> %s\n' "$*"; }
if want env || want run; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv ||
    { echo "No NVIDIA GPU: run this on the Vast.ai instance." >&2; exit 1; }
fi
mkdir -p "$WORK"

if want code; then
  step "MLN code"
  [ -d "$CODE/.git" ] || git clone https://github.com/AmirMaEl/MLN.git "$CODE"
  git -C "$CODE" cat-file -e "$MLN_COMMIT^{commit}" 2>/dev/null || git -C "$CODE" fetch origin
  git -C "$CODE" checkout -q --detach "$MLN_COMMIT"
  [ -z "$(git -C "$CODE" status --porcelain --untracked-files=no)" ] || { echo "MLN code was modified: $CODE" >&2; exit 1; }
  echo "commit $MLN_COMMIT"
fi

export PYTHONNOUSERSITE=1
if want env; then
  step "Python environment (separate from LE-VAR's)"
  # Versions from MLN's setup.sh and requirements.txt. Left out, because the MLN method does not use
  # them: flash-attn (Infinity), ninja/nvcc (HART), gradio (demo).
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    BASE="${PYTHON:-python3}"
    "$BASE" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))' ||
      { echo "Python 3.10-3.12 needed; set PYTHON=/path/to/python" >&2; exit 1; }
    rm -rf "$ENV"
    "$BASE" -m venv "$ENV" || { rm -rf "$ENV"; PYTHONNOUSERSITE= "$BASE" -m pip install virtualenv; "$BASE" -m virtualenv "$ENV"; }
  fi
  "$PY" -m pip install -q -U pip
  "$PY" -m pip install "torch==${TORCH_VERSION:-2.5.1}" "torchvision==${TORCHVISION_VERSION:-0.20.1}" \
    --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
  # headless OpenCV: same module, but does not need the libGL system package
  sed -E '/^(gradio|ninja|torch|torchvision)\b/d; s/^opencv-python\b/opencv-python-headless/' \
    "$CODE/requirements.txt" > "$WORK/requirements.txt"
  "$PY" -m pip install -r "$WORK/requirements.txt" torchmetrics==1.6.0 lpips==0.1.4
  "$PY" -m pip check
  "$PY" - <<'PY' || { echo "PyTorch cannot use this GPU. For RTX 50-series: TORCH_VERSION=2.7.1 TORCHVISION_VERSION=0.22.1 TORCH_INDEX=https://download.pytorch.org/whl/cu128" >&2; exit 1; }
import torch
x = torch.randn(256, 256, device='cuda')
assert torch.isfinite(x @ x).all()
print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))
PY
  (cd "$CODE" && "$PY" -c "import methods.mln; print('MLN imports ok')")
fi

fetch() {  # repo file
  local dst="$W/$1/$2"
  [ -s "$dst" ] && return
  mkdir -p "$(dirname "$dst")"; echo "  $1/$2"
  curl -fL --retry 8 --retry-all-errors -C - -sS -o "$dst.part" "https://huggingface.co/$1/resolve/main/$2"
  mv "$dst.part" "$dst"
}
if want weights; then
  step "weights (~22 GB)"
  L=openai/clip-vit-large-patch14; G=laion/CLIP-ViT-bigG-14-laion2B-39B-b160k
  for f in config.json merges.txt vocab.json tokenizer.json tokenizer_config.json special_tokens_map.json preprocessor_config.json; do
    fetch $L $f; fetch $G $f; done
  for r in yresearch/VQVAE-Switti yresearch/Switti; do fetch $r config.json; fetch $r model.safetensors; done
  fetch $L model.safetensors
  # bigG: the .bin files, as in MLN's setup.sh
  for f in pytorch_model.bin.index.json pytorch_model-00002-of-00002.bin pytorch_model-00001-of-00002.bin; do fetch $G $f; done
  du -sh "$W"
fi

if want data; then
  step "PIE-Bench"
  if [ ! -f "$PIE_ROOT/mapping_file.json" ]; then
    [ "$PIE_ROOT" = data/PIE_Bench ] || { echo "not found: $PIE_ROOT/mapping_file.json" >&2; exit 1; }
    [ -d "$WORK/cpam/.git" ] || git clone -q --depth 1 --branch cpam "$(git remote get-url origin)" "$WORK/cpam"
    git -C "$WORK/cpam" archive HEAD data/PIE_Bench | tar x
  fi
  echo "$(find "$PIE_ROOT/annotation_images" -name '*.jpg' | wc -l) images in $PIE_ROOT"
fi

export CLIP_MODEL="$W/openai/clip-vit-large-patch14" TORCH_HOME="$WORK/torch" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ARGS=(--mln_dir "$CODE" --weights "$W" --pie_root "$PIE_ROOT" --out_dir "$OUT" --cases "$CASES" --case_set "$CASE_SET" --variants "$VARIANTS")
if want run; then step "editing"; "$PY" tools/check_mln_official.py run "${ARGS[@]}"; fi
if want report; then
  step "scoring"; "$PY" tools/check_mln_official.py report "${ARGS[@]}"
  tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
  echo "to copy home: $(realpath "$OUT.tar.gz")"
fi
