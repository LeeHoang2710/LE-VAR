# Inspecting Infinity cross-attention locally

`tools/dump_cross_attention.py` saves head-averaged cross-attention for a source and a
target prompt at every scale, transformer block and prompt token. It runs on CPU or GPU.

```bash
export PYTHONPATH=/mnt/data/hoang/pydeps/infinity   # extra deps on the CPU server
python tools/dump_cross_attention.py --weights /mnt/data/hoang/weights/infinity \
  --ids 1 --out_dir /mnt/data/hoang/xattn
# or any image
python tools/dump_cross_attention.py --weights ... --image dog.png --name mydog \
  --source_prompt "A photo of a sitting dog." --target_prompt "A photo of a jumping dog."

python tools/xattn_viewer/serve.py --dir /mnt/data/hoang/xattn   # http://127.0.0.1:8784
```

- `fixed`: all scales see the source image tokens, so only the prompt differs.
- `regen`: scales from `--regen_start` (default 7) are sampled per prompt, without CFG.
- Server protection: nice 19, `--threads` (16), first OOM victim, and exit when the process
  exceeds `--max_rss_gb` (24) or server available memory drops below `--min_free_gb` (20).
- `.bin` files are little-endian uint16 `[block, token position over all scales, prompt token]`,
  probability x 65535.

PIE-Bench: `--pie_ids one_per_type` (first case of each of the 10 types) or a comma list of ids.
`python tools/xattn_viewer/overview.py --dir <out_dir>` then writes `overview.png` and
`overview.csv`, which score each difference map against the given edit mask.

Final edit masks are always the intersection with the given mask: the quantile is taken inside
it and the result is clipped to its exact pixels (`edit_mask_<map>.png`, written by overview.py).
AUC and precision are computed before the intersection.
