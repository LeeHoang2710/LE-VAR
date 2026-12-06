# Run LE-VAR with Infinity-2B at 1M on Vast.ai

Run the commands below **in order** in the terminal of a new Vast.ai instance. The setup script installs packages, checks CUDA, checks out `test-query`, and downloads Infinity-2B, the d32reg VAE, FLAN-T5-XL, and the included IMBA dataset. You do not need to run separate `pip` or weight-download commands.

## Step 1 — Create and connect to the instance

Select a Docker instance with an **A100 80 GB or H100 80 GB**, at least **100 GB of instance disk**, and this image:

```text
pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
```

Open the instance terminal, or SSH into it using the connection command shown by Vast.ai. The image must include PyTorch 2.5.1 and a CUDA development toolkit; the setup script checks both before installing the remaining packages. Disk size [cannot be increased after instance creation](https://github.com/vast-ai/docs/blob/main/guides/get-started/quickstart.mdx).

## Step 2 — Download the setup script

```bash
cd /workspace
curl -fsSL https://raw.githubusercontent.com/LeeHoang2710/LE-VAR/test-query/scripts/setup_vastai.sh -o setup_vastai.sh
```

## Step 3 — Install code, packages, and weights

```bash
bash /workspace/setup_vastai.sh
```

Wait for `Setup complete in /workspace/LE-VAR`. The script can be rerun after an interrupted download:

```bash
bash /workspace/setup_vastai.sh
```

It clones or updates only `test-query`, installs system and Python dependencies including FlashAttention, and downloads only the required [Infinity](https://huggingface.co/FoundationVision/Infinity/tree/main) and [FLAN-T5-XL](https://huggingface.co/google/flan-t5-xl/tree/main) weights. It verifies Python imports and CUDA at the end. Run it as root, or with an account that has `sudo`.

## Step 4 — Enter the repository and confirm the branch

```bash
cd /workspace/LE-VAR
git branch --show-current
```

The branch should print `test-query`.

## Step 5 — Run one 1M edit

Record 38 asks to replace apples with oranges. The default selects target-prompt $R_1'$ and **adaptive target-mask refinement** for foreground/object edits:

```bash
bash scripts/run_imba_1m.sh --index 38
```

Check that the result exists:

```bash
ls -lh results/imba_1m_r1prime_038.png
```

The PNG shows the original image, the target prompt, and the edited image.

## Step 6 — Compare adaptive and fixed target masks

Save a fixed-mask run to a separate filename:

```bash
bash scripts/run_imba_1m.sh --index 38 --no-mask-refinement --output results/imba_038_fixed.png
```

To give a new object more room, increase the target envelope from the default `0.25` to `0.40`:

```bash
bash scripts/run_imba_1m.sh --index 38 --target-mask-envelope 0.40 --output results/imba_038_wide.png
```

The stored IMBA mask marks the **source object**. For foreground/object edits, LE-VAR starts with an expanded target mask, then uses attention to `object_prompt` to add regions inside the envelope for later VAR scales. It does **not** force the new object to fit the old silhouette. This is a bounded estimate of a target mask, not a ground-truth target shape; a change outside the envelope cannot be created by this mask controller. For background edits, the source object is protected and target-mask refinement is disabled.

## Step 7 — Run more cases

Run the next ten records after case 38, loading the model once:

```bash
bash scripts/run_imba_1m.sh --all --start 39 --limit 10
```

Find their outputs in `results/imba_1m_r1prime/`. To run all 104 records:

```bash
bash scripts/run_imba_1m.sh --all
```

For a source-owned first-scale comparison, use a separate output path:

```bash
bash scripts/run_imba_1m.sh --index 38 --first-scale source --output results/imba_038_r1.png
```

For cases with `retain_object=true`, you can adjust object-only source-attention reuse with `--retain-start-scale`, `--retain-start-layer`, and `--retain-weight`. All these flags are accepted by `scripts/run_imba_1m.sh` and passed to the editor.

## Files and limits

- [`scripts/setup_vastai.sh`](../scripts/setup_vastai.sh): code checkout, package installation, weight download, and checks.
- [`scripts/download_weights.py`](../scripts/download_weights.py): selective model downloads called by setup.
- [`scripts/run_imba_1m.sh`](../scripts/run_imba_1m.sh): Infinity-2B and the 1M schedule.
- [Methodology](LEVAR_METHOD.md): mask, attention, AdaLN, and code-merge equations.

Full 2B CUDA inference has not yet been verified for this refactor. Run Step 5 before the full dataset. Preserve results before destroying the instance because [container storage is deleted](https://github.com/vast-ai/docs/blob/main/guides/instances/storage/types.mdx).
