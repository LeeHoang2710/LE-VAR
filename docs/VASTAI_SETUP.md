# Run LE-VAR with Infinity-2B at 1M on Vast.ai

This setup uses the `test-query` branch, the included 104-case IMBA dataset, the **Infinity-2B** checkpoint, the matching **d32reg VAE**, and **FLAN-T5-XL**. Package installation, code checkout, and weight downloads are implemented in scripts. The generation wrapper always selects `--pn 1M`.

> LE-VAR inference has not yet been executed on a CUDA host. Run one case first to confirm the environment before processing the full dataset.

## 1. Create a Vast.ai instance

Choose a Docker instance with an **A100 80 GB or H100 80 GB** as a conservative starting point for Infinity-2B, T5, and two visual KV histories. Use this custom image:

```text
pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
```

Allocate **at least 100 GB of instance disk**. The selected model files alone are roughly 22 GB; package builds, image layers, caches, and results need more space. Vast says instance disk size [cannot be increased after creation](https://github.com/vast-ai/docs/blob/main/guides/get-started/quickstart.mdx). Add an SSH key if using SSH, then connect using the command Vast displays for your instance.

The setup script checks for a visible NVIDIA GPU, CUDA development toolkit, and PyTorch 2.5.1. The image is published on [Docker Hub](https://hub.docker.com/r/pytorch/pytorch/tags?page=4); [FlashAttention-2](https://github.com/Dao-AILab/flash-attention#installation-and-features) requires CUDA 12+.

## 2. Call the setup script

In the Vast terminal, run this single bootstrap command:

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/LeeHoang2710/LE-VAR/test-query/scripts/setup_vastai.sh)
```

The script installs system and Python packages, clones or updates `/workspace/LE-VAR` on `test-query`, downloads the weights to `/workspace/LE-VAR/weights`, and verifies imports. Re-running it is safe when a download is interrupted. It requires root or `sudo` for system packages. To change the workspace, set `LEVAR_WORKSPACE` before calling it.

The downloader selects only `infinity_2b_reg.pth` and `infinity_vae_d32reg.pth` from [FoundationVision/Infinity](https://huggingface.co/FoundationVision/Infinity/tree/main), plus the safetensors shards and tokenizer/config files from [google/flan-t5-xl](https://huggingface.co/google/flan-t5-xl/tree/main). It does not download the alternative TensorFlow, Flax, or PyTorch T5 files.

## 3. Run Infinity-2B at 1M

Run one included IMBA case first (record 38 changes apples to oranges):

```bash
bash /workspace/LE-VAR/scripts/run_imba_1m.sh --index 38
```

Output: `/workspace/LE-VAR/results/imba_1m_r1prime_038.png`. Each exported PNG places the original image on the left, the new image on the right, and the target text prompt above them. The default uses the target-prompt first scale $R_1'$. To compare against the original source-owned $R_1$, run:

```bash
bash /workspace/LE-VAR/scripts/run_imba_1m.sh --index 38 --first-scale source
```

That output is `/workspace/LE-VAR/results/imba_1m_r1_038.png`. To run all 104 cases with $R_1'$, call:

```bash
bash /workspace/LE-VAR/scripts/run_imba_1m.sh --all
```

Outputs go to `/workspace/LE-VAR/results/imba_1m_r1prime/`. For a short batch at the same 1M schedule, use `bash /workspace/LE-VAR/scripts/run_imba_1m.sh --all --limit 5`.

To run the ten records after case 38 with one model load, use `bash /workspace/LE-VAR/scripts/run_imba_1m.sh --all --start 39 --limit 10`. This exports records 39–48 as individual PNG comparisons in the same results directory.

The runner now uses each record's `object`, `retain_object`, and `object_prompt` annotations. For a fixed-mask comparison, run `bash /workspace/LE-VAR/scripts/run_imba_1m.sh --index 38 --no-mask-refinement`. To allow a larger shape change, pass `--target-mask-envelope 0.4`; the initial dilation is controlled by `--target-mask-scale 0.1`. For `retain_object=True` cases, `--retain-start-scale`, `--retain-start-layer`, and `--retain-weight` control when and how strongly source-object attention is reused.

## Script files

| File | Purpose |
| --- | --- |
| [`scripts/setup_vastai.sh`](../scripts/setup_vastai.sh) | Installs packages, checks CUDA, pulls `test-query`, downloads weights, and checks imports. |
| [`scripts/download_weights.py`](../scripts/download_weights.py) | Selectively downloads and verifies the 2B model, VAE, and T5 files. Called by setup; can be rerun alone. |
| [`scripts/run_imba_1m.sh`](../scripts/run_imba_1m.sh) | Calls the editor with Infinity-2B and the fixed 1M schedule; selects prompt-driven $R_1'$ by default. |

The [methodology](LEVAR_METHOD.md) explains LE-VAR's attention routing. Preserve any outputs you need before destroying the instance: Vast states that [destroying an instance deletes its container storage](https://github.com/vast-ai/docs/blob/main/guides/instances/storage/types.mdx).
