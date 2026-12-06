"""Download only the Infinity-2B, matching VAE, and FLAN-T5-XL inference files."""

from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'weights'
WEIGHTS.mkdir(exist_ok=True)

for name in ('infinity_2b_reg.pth', 'infinity_vae_d32reg.pth'):
    path = Path(hf_hub_download(
        repo_id='FoundationVision/Infinity', filename=name, local_dir=WEIGHTS,
    ))
    if path.stat().st_size < 1_000_000:
        raise RuntimeError(f'Incomplete checkpoint: {path}')
    print(f'{path}: {path.stat().st_size / 1e9:.2f} GB')

t5_dir = WEIGHTS / 'flan-t5-xl'
snapshot_download(
    repo_id='google/flan-t5-xl',
    local_dir=t5_dir,
    allow_patterns=[
        'config.json', 'tokenizer.json', 'tokenizer_config.json',
        'special_tokens_map.json', 'spiece.model',
        'model.safetensors.index.json',
        'model-00001-of-00002.safetensors',
        'model-00002-of-00002.safetensors',
    ],
)
for name in (
    'config.json', 'model.safetensors.index.json',
    'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
):
    path = t5_dir / name
    if not path.is_file() or (name.endswith('.safetensors') and path.stat().st_size < 1_000_000):
        raise RuntimeError(f'Missing or incomplete T5 file: {path}')
if not (t5_dir / 'tokenizer.json').is_file() and not (t5_dir / 'spiece.model').is_file():
    raise RuntimeError(f'Missing T5 tokenizer files in {t5_dir}')
print(f'Weights ready in {WEIGHTS}')
