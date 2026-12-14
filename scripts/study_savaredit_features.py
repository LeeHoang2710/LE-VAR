"""Infinity-2B probes inspired by SAVAREdit Figures 4 and 5 on camp-mask.

This is a focused diagnostic, not an implementation of SAVAREdit's complete editor.
It uses the branch's Infinity backbone without invoking CAMP or LE-VAR editing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from savaredit_feature_helpers import Injector, mean_attention_rows, parse_indices


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import torch
import torch.nn.functional as F
from infinity.models.basic import apply_rotary_emb
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from tools.run_infinity import (
    encode_prompt,
    load_infinity,
    load_tokenizer,
    load_visual_tokenizer,
    transform,
)


def pca_rgb(feature: torch.Tensor, height: int, width: int) -> np.ndarray:
    """Three principal feature components, normalized to display RGB."""
    x = feature.detach().float().reshape(height * width, -1)
    if x.shape[0] < 4:
        raise ValueError("PCA needs at least four spatial cells")
    x = x - x.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=3, center=False, niter=5)
    rgb = (x @ v[:, :3]).cpu().numpy().reshape(height, width, 3)
    for channel in range(3):
        lo, hi = np.percentile(rgb[..., channel], [1, 99])
        rgb[..., channel] = np.clip((rgb[..., channel] - lo) / max(hi - lo, 1e-6), 0, 1)
    return (rgb * 255).astype(np.uint8)


def heatmap(value: torch.Tensor, height: int, width: int) -> np.ndarray:
    x = value.detach().float().cpu().numpy().reshape(height, width)
    lo, hi = np.percentile(x, [1, 99])
    return np.clip((x - lo) / max(hi - lo, 1e-8), 0, 1)


def word_positions(tokenizer, prompt: str, word: str) -> list[int]:
    sentence = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    query = tokenizer(word, add_special_tokens=False)["input_ids"]
    matches = [i + j for i in range(len(sentence) - len(query) + 1)
               if sentence[i:i + len(query)] == query for j in range(len(query))]
    if not matches:
        raise ValueError(f"{word!r} did not match a T5 token span in {prompt!r}; "
                         "try the exact word form used in the prompt")
    return matches


@dataclass
class Capture:
    scales: set[int]
    layers: set[int]
    kinds: set[str]
    features: dict[tuple[str, int, int], torch.Tensor] = field(default_factory=dict)
    current_scale: int = -1
    handles: list = field(default_factory=list)
    display_scale: int | None = None
    display_layer: int | None = None
    word_indices: list[int] = field(default_factory=list)
    ca_map: torch.Tensor | None = None
    sa_distribution: torch.Tensor | None = None
    sa_center_map: torch.Tensor | None = None
    sa_current_mass: float | None = None
    schedule: list | None = None
    model: object = None

    def attach(self):
        for li in self.layers:
            block = self.model.unregistered_blocks[li]
            self.handles.append(block.register_forward_pre_hook(self._scale_hook, with_kwargs=True))
            for kind in self.kinds:
                module = getattr(block, kind)
                self.handles.append(module.register_forward_hook(self._feature_hook(kind, li)))
            if li == self.display_layer:
                self.handles.append(block.ca.register_forward_pre_hook(self._ca_hook))
                self.handles.append(block.sa.register_forward_pre_hook(self._sa_hook))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _scale_hook(self, module, args, kwargs):
        self.current_scale = int(kwargs["scale_ind"])

    def _feature_hook(self, kind: str, layer: int):
        def hook(module, args, output):
            if self.current_scale in self.scales:
                # Clone now: the enclosing block may multiply the result in place.
                self.features[kind, self.current_scale, layer] = output.detach().to("cpu", dtype=torch.float16).clone()
        return hook

    def _ca_hook(self, module, args):
        if self.current_scale != self.display_scale or not self.word_indices:
            return
        q_in, ca_kv = args
        compact, offsets, _ = ca_kv
        if q_in.shape[0] != 1:
            raise ValueError("The source visualization expects batch size 1")
        q = module.mat_q(q_in).reshape(1, -1, module.num_heads, module.head_dim).float()
        kv = F.linear(compact, module.mat_kv.weight,
                      torch.cat((module.zero_k_bias, module.v_bias)))
        k = kv.reshape(-1, 2, module.num_heads, module.head_dim)[:, 0].float()
        key_count = int(offsets[1])
        scores = torch.einsum("blhd,thd->bhlt", q, k[:key_count]) * module.scale
        attention = scores.softmax(-1)
        indices = [i for i in self.word_indices if i < key_count]
        if not indices:
            raise ValueError("Selected word is outside the text sequence")
        self.ca_map = attention[..., indices].sum(-1).mean(1).squeeze(0).detach().cpu()

    def _sa_hook(self, module, args):
        if self.current_scale != self.display_scale:
            return
        x = args[0]
        if x.shape[0] != 1:
            raise ValueError("The source visualization expects batch size 1")
        batch, length, channels = x.shape
        bias = torch.cat((module.q_bias, module.zero_k_bias, module.v_bias))
        qkv = F.linear(x, module.mat_qkv.weight, bias).reshape(
            batch, length, 3, module.num_heads, module.head_dim)
        if module.using_flash:
            q, k, _ = qkv.unbind(2)
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            previous = None if module.cached_k is None else module.cached_k.transpose(1, 2)
        else:
            q, k, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            previous = module.cached_k
        if module.cos_attn:
            scale = module.scale_mul_1H11.clamp_max(module.max_scale_mul).exp()
            if module.using_flash:
                scale = scale.permute(0, 2, 1, 3)
            q = F.normalize(q, dim=-1, eps=1e-12) * scale
            k = F.normalize(k, dim=-1, eps=1e-12)
        if self.model.rope2d_freqs_grid is not None:
            # apply_rotary_emb expects the native layout of the selected attention implementation.
            q_native = q.transpose(1, 2) if module.using_flash else q
            k_native = k.transpose(1, 2) if module.using_flash else k
            q_native, k_native = apply_rotary_emb(
                q_native, k_native, self.schedule, self.model.rope2d_freqs_grid,
                module.pad_to_multiplier, module.rope2d_normalized_by_hw, self.current_scale)
            q = q_native.transpose(1, 2) if module.using_flash else q_native
            k = k_native.transpose(1, 2) if module.using_flash else k_native
        all_k = k if previous is None else torch.cat((previous, k), dim=2)
        self.sa_distribution = mean_attention_rows(q, all_k, module.scale)
        center_current = self.sa_distribution[length // 2, -length:].float()
        self.sa_current_mass = float(center_current.sum().item())
        self.sa_center_map = center_current / center_current.sum().clamp_min(1e-12)


def source_replay(model, vae, source_bits, source_condition, schedule, capture: Capture):
    """Teacher-force source residuals through official Infinity block modules."""
    compact, _, offsets, max_len = source_condition
    compact = model.text_norm(compact)
    pooled = model.text_proj_for_sos((compact, offsets, max_len))
    ca_kv = (model.text_proj_for_ca(compact), offsets, max_len)
    with torch.amp.autocast("cuda", enabled=False):
        ada = model.shared_ada_lin(pooled.float()).float().contiguous()
    stage = pooled.unsqueeze(1) + model.pos_start
    summed = None
    capture.model = model
    capture.schedule = schedule
    capture.attach()
    for block in model.unregistered_blocks:
        block.sa.kv_caching(True)
    try:
        for si, bits in enumerate(source_bits):
            capture.current_scale = si
            hidden = stage
            for chunk_idx, chunk in enumerate(model.block_chunks):
                if model.add_lvl_embeding_only_first_block:
                    if chunk_idx == 0:
                        hidden = model.add_lvl_embeding(hidden, si, schedule)
                else:
                    hidden = model.add_lvl_embeding(hidden, si, schedule)
                for block in chunk.module:
                    hidden = block(x=hidden, cond_BD=ada, ca_kv=ca_kv,
                                   attn_bias_or_two_vector=None, scale_schedule=schedule,
                                   rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=si)
            if si + 1 < len(source_bits):
                codes = vae.quantizer.lfq.indices_to_codes(bits, label_type="bit_label")
                up = F.interpolate(codes, size=schedule[-1], mode=vae.quantizer.z_interplote_up)
                summed = up if summed is None else summed + up
                stage = F.interpolate(summed, size=schedule[si + 1], mode=vae.quantizer.z_interplote_up)
                stage = stage.squeeze(-3).flatten(2).transpose(1, 2)
                stage = model.word_embed(model.norm0_ve(stage))
    finally:
        for block in model.unregistered_blocks:
            block.sa.kv_caching(False)
        capture.close()


def generate(model, vae, condition, schedule, seed, cfg, top_k, top_p,
             injector: Injector | None):
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, image = model.autoregressive_infer_cfg(
                vae=vae, scale_schedule=schedule, label_B_or_BLT=condition,
                B=1, g_seed=seed, cfg_list=[cfg] * len(schedule),
                tau_list=[1.0] * len(schedule), cfg_insertion_layer=[0],
                top_k=top_k, top_p=top_p, returns_vemb=1, vae_type=32,
                ret_img=True, inference_mode=True)
        if injector is not None and injector.calls != 1:
            raise RuntimeError(f"Injection hook ran {injector.calls} times; expected exactly one")
        return Image.fromarray(image[0].cpu().numpy()[..., ::-1].copy(), mode="RGB")
    finally:
        if injector is not None:
            injector.close()


def score_ssim(source: Image.Image, generated: Image.Image) -> float:
    from skimage.metrics import structural_similarity
    a = np.asarray(source.convert("L"), dtype=np.uint8)
    b = np.asarray(generated.resize(source.size).convert("L"), dtype=np.uint8)
    return float(structural_similarity(a, b, data_range=255))


def clip_cosines(images: list[Image.Image], prompt: str, checkpoint: str) -> list[float]:
    """Optional CPU CLIP cosine scores; the checkpoint and normalization are recorded."""
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(checkpoint).eval().cpu()
    processor = CLIPProcessor.from_pretrained(checkpoint)
    with torch.inference_mode():
        text = processor(text=[prompt], return_tensors="pt", padding=True, truncation=True)
        text_feature = F.normalize(model.get_text_features(**text).float(), dim=-1)
        scores = []
        for image in images:
            pixels = processor(images=image, return_tensors="pt")["pixel_values"]
            image_feature = F.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1)
            scores.append(float((image_feature * text_feature).sum().item()))
    return scores


def save_feature_panel(source_image, capture, scale, layer, word, out_dir):
    import matplotlib.pyplot as plt
    _, height, width = capture.schedule[scale]
    images = [source_image]
    labels = ["Source image"]
    for kind in ("sa", "ca", "ffn"):
        images.append(pca_rgb(capture.features[kind, scale, layer][0], height, width))
        labels.append(f"f{kind.upper()} PCA")
    if capture.ca_map is None or capture.sa_distribution is None:
        raise RuntimeError("Attention hooks did not capture CA/SA maps")
    sa_rgb = pca_rgb(capture.sa_distribution, height, width)
    images.extend([heatmap(capture.ca_map, height, width),
                   sa_rgb])
    labels.extend([f"CA for {word!r}", "SA attention PCA"])
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.5))
    for ax, image, label in zip(axes, images, labels):
        ax.imshow(image, cmap="inferno" if isinstance(image, np.ndarray) and image.ndim == 2 else None)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"Infinity-2B source replay | zero-based scale {scale}, layer {layer}")
    fig.tight_layout()
    fig.savefig(out_dir / "figure4_probe.png", dpi=160)
    plt.close(fig)
    for kind in ("sa", "ca", "ffn"):
        Image.fromarray(pca_rgb(capture.features[kind, scale, layer][0], height, width)).save(
            out_dir / f"f{kind}_pca.png")
    Image.fromarray(sa_rgb).save(out_dir / "sa_attention_pca.png")
    plt.imsave(out_dir / "sa_center_query.png",
               heatmap(capture.sa_center_map, height, width), cmap="inferno")
    (out_dir / "sa_attention_meta.json").write_text(json.dumps({
        "query": "center spatial cell",
        "key_count": int(capture.sa_distribution.shape[1]),
        "current_scale_key_count": height * width,
        "center_query_current_scale_mass": capture.sa_current_mass,
        "main_panel": "PCA of every current-scale query's attention over all visible keys",
        "secondary_panel": "center-query attention renormalized within current-scale keys",
    }, indent=2))


def save_sweep_grid(source, baseline, entries, scales, layers, out_dir,
                    filename="figure5_sweep.png"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(scales) + 1, len(layers) + 1,
                             figsize=(2.3 * (len(layers) + 1), 2.3 * (len(scales) + 1)),
                             squeeze=False)
    axes[0, 0].imshow(source)
    axes[0, 0].set_title("Source")
    for col, layer in enumerate(layers, start=1):
        axes[0, col].imshow(baseline)
        axes[0, col].set_title(f"Baseline | L{layer}")
    for row, scale in enumerate(scales, start=1):
        axes[row, 0].imshow(source)
        axes[row, 0].set_ylabel(f"S{scale}")
        for col, layer in enumerate(layers, start=1):
            axes[row, col].imshow(entries[scale, layer])
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=130)
    plt.close(fig)


def save_paired_grid(source, baseline, entries, scales, layers, out_dir):
    """Put fFFN and fSA interventions next to each other at each position."""
    import matplotlib.pyplot as plt
    kinds = ("ffn", "sa")
    columns = 1 + len(layers) * len(kinds)
    fig, axes = plt.subplots(len(scales) + 1, columns,
                             figsize=(2.3 * columns, 2.3 * (len(scales) + 1)),
                             squeeze=False)
    axes[0, 0].imshow(source)
    axes[0, 0].set_title("Source")
    for li, layer in enumerate(layers):
        for ki, kind in enumerate(kinds):
            col = 1 + li * len(kinds) + ki
            axes[0, col].imshow(baseline)
            axes[0, col].set_title(f"Baseline | L{layer} f{kind.upper()}")
    for row, scale in enumerate(scales, start=1):
        axes[row, 0].imshow(source)
        axes[row, 0].set_ylabel(f"S{scale}")
        for li, layer in enumerate(layers):
            for ki, kind in enumerate(kinds):
                axes[row, 1 + li * len(kinds) + ki].imshow(entries[kind, scale, layer])
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_dir / "figure5_sa_vs_ffn.png", dpi=130)
    plt.close(fig)


def save_score_heatmap(rows, scales, layers, out_dir, with_clip,
                       filename="score_heatmap.png"):
    import matplotlib.pyplot as plt
    key = "delta_diagnostic_reward" if with_clip else "delta_ssim_gray"
    values = {(int(row["scale"]), int(row["layer"])): float(row[key]) for row in rows[1:]}
    matrix = np.array([[values[scale, layer] for layer in layers] for scale in scales])
    bound = max(float(np.abs(matrix).max()), 1e-6)
    fig, ax = plt.subplots(figsize=(max(5, len(layers) * 0.9), max(4, len(scales) * 0.65)))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(len(layers)), labels=[str(layer) for layer in layers])
    ax.set_yticks(range(len(scales)), labels=[str(scale) for scale in scales])
    ax.set_xlabel("Transformer layer (zero-based)")
    ax.set_ylabel("Scale (zero-based)")
    ax.set_title(key + " vs no injection")
    for row, scale in enumerate(scales):
        for col, layer in enumerate(layers):
            ax.text(col, row, f"{values[scale, layer]:+.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("features", "sweep"), required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--source-prompt", required=True)
    parser.add_argument("--target-prompt", help="Required in sweep mode")
    parser.add_argument("--word", help="Source-prompt word to visualize in CA (features mode)")
    parser.add_argument("--scale", type=int, default=None,
                        help="Zero-based feature-panel scale; defaults to the last scale")
    parser.add_argument("--layer", type=int, default=0, help="Zero-based feature-panel layer")
    parser.add_argument("--scales", default="0,2,4,5,6,7,8,10,12")
    parser.add_argument("--layers", default="0,2,4,6,8,10")
    parser.add_argument("--feature", choices=("ffn", "sa", "ca", "sa-vs-ffn"), default="ffn",
                        help="sa injects the self-attention output fSA; sa-vs-ffn runs a paired sweep")
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--cfg", type=float, default=1.0,
                        help="1 avoids CFG branch ambiguity; same value is used for all variants")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--top-p", type=float, default=0.97)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", choices=("0.06M", "0.25M", "1M"), default="1M")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--vae-path", type=Path, required=True)
    parser.add_argument("--t5-path", default="weights/flan-t5-xl")
    parser.add_argument("--clip-model", default=None,
                        help="Optional CLIP checkpoint, e.g. openai/clip-vit-base-patch32")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    missing = [
        (label, path.resolve()) for label, path in (
            ("source image (--image)", args.image),
            ("Infinity checkpoint (--model-path)", args.model_path),
            ("VAE checkpoint (--vae-path)", args.vae_path),
        ) if not path.is_file()
    ]
    if missing:
        details = "\n".join(f"  {label}: {path}" for label, path in missing)
        hint = ("\nExample repository image: "
                "datasets/final_dataset_IMBA/images/cat.jpeg"
                "\nDownload missing checkpoints with: python scripts/download_weights.py")
        raise SystemExit(f"Missing required file(s):\n{details}{hint}")
    if not torch.cuda.is_available():
        raise SystemExit("Infinity-2B requires an NVIDIA CUDA GPU")
    if not 0 <= args.weight <= 1:
        parser.error("--weight must be in [0, 1]")
    if args.cfg < 1:
        parser.error("--cfg must be >= 1")
    if args.mode == "sweep" and not args.target_prompt:
        parser.error("--target-prompt is required in sweep mode")
    args.out.mkdir(parents=True, exist_ok=True)
    schedule = [(1, h, w) for _, h, w in dynamic_resolution_h_w[1.0][args.resolution]["scales"]]
    feature_scale = len(schedule) - 1 if args.scale is None else args.scale
    scales = ([feature_scale] if args.mode == "features" else parse_indices(args.scales, len(schedule)))
    layers = ([args.layer] if args.mode == "features" else parse_indices(args.layers, 32))
    injection_kinds = ("ffn", "sa") if args.feature == "sa-vs-ffn" else (args.feature,)
    if min(scales) < 0 or max(scales) >= len(schedule) or min(layers) < 0 or max(layers) >= 32:
        parser.error("Scale or layer index out of range")

    class VAEArgs:
        vae_type = 32
        apply_spatial_patchify = 0
        vae_path = str(args.vae_path)

    tokenizer, text_encoder = load_tokenizer(args.t5_path)
    vae = load_visual_tokenizer(VAEArgs)
    vae.eval().requires_grad_(False)
    model = load_infinity(
        rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0, pn=args.resolution, use_bit_label=1,
        add_lvl_embeding_only_first_block=0, model_path=str(args.model_path),
        scale_schedule=None, vae=vae, device="cuda",
        model_kwargs=dict(depth=32, embed_dim=2048, num_heads=16,
                          drop_path_rate=0.1, mlp_ratio=4, block_chunks=8),
        text_channels=2048, apply_spatial_patchify=0, use_flex_attn=False, bf16=True)
    source_condition = encode_prompt(tokenizer, text_encoder, args.source_prompt)
    target_condition = (encode_prompt(tokenizer, text_encoder, args.target_prompt)
                        if args.mode == "sweep" else None)
    height, width = schedule[-1][1:]
    source_tensor = transform(Image.open(args.image).convert("RGB"), height * 16, width * 16)
    source_image = Image.fromarray(((source_tensor.permute(1, 2, 0).numpy() + 1) * 127.5)
                                   .clip(0, 255).astype(np.uint8))
    source_image.save(args.out / "source.png")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, _, source_bits, _, _ = vae.encode(source_tensor.unsqueeze(0).cuda(),
                                                scale_schedule=schedule)
    if len(source_bits) != len(schedule):
        raise RuntimeError("VAE residual count differs from model scale count")
    capture = Capture(set(scales), set(layers),
                      {"sa", "ca", "ffn"} if args.mode == "features" else set(injection_kinds))
    if args.mode == "features":
        if not args.word:
            parser.error("--word is required in features mode")
        capture.display_scale, capture.display_layer = feature_scale, args.layer
        capture.word_indices = word_positions(tokenizer, args.source_prompt, args.word)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        source_replay(model, vae, source_bits, source_condition, schedule, capture)
    if args.mode == "features":
        save_feature_panel(source_image, capture, feature_scale, args.layer, args.word, args.out)
        (args.out / "run.json").write_text(json.dumps({
            "source_image": str(args.image), "source_prompt": args.source_prompt,
            "word": args.word, "scale": feature_scale, "layer": args.layer,
            "resolution": args.resolution,
            "backbone": "camp-mask Infinity-2B (without CAMP routing)",
            "scope": "feature and attention diagnostic; not full SAVAREdit",
        }, indent=2))
        print(f"Saved {args.out / 'figure4_probe.png'}")
        return

    baseline = generate(model, vae, target_condition, schedule, args.seed, args.cfg,
                        args.top_k, args.top_p, None)
    baseline.save(args.out / "baseline.png")
    rows = [{"scale": "baseline", "layer": "baseline", "feature": "none", "weight": 0,
             "ssim_gray": score_ssim(source_image, baseline), "image": "baseline.png",
             "pixel_mae_from_baseline": 0.0}]
    entries = {}
    baseline_array = np.asarray(baseline, dtype=np.float32)
    for kind in injection_kinds:
        for scale in scales:
            for layer in layers:
                key = (kind, scale, layer)
                if key not in capture.features:
                    raise RuntimeError(f"Missing cached source feature {key}")
                injector = Injector(model, capture.features[key], scale, layer, kind, args.weight)
                image = generate(model, vae, target_condition, schedule, args.seed, args.cfg,
                                 args.top_k, args.top_p, injector)
                pixel_mae = float(np.abs(np.asarray(image, dtype=np.float32) - baseline_array).mean())
                if args.weight == 0 and pixel_mae != 0:
                    raise RuntimeError("A zero-weight injection changed the seeded baseline")
                name = f"s{scale:02d}_l{layer:02d}_{kind}.png"
                image.save(args.out / name)
                entries[kind, scale, layer] = image
                row = {"scale": scale, "layer": layer, "feature": kind,
                       "weight": args.weight, "ssim_gray": score_ssim(source_image, image),
                       "image": name, "pixel_mae_from_baseline": pixel_mae}
                rows.append(row)
                print(row, flush=True)
    if args.clip_model:
        all_images = [baseline] + [entries[row["feature"], int(row["scale"]), int(row["layer"])]
                                   for row in rows[1:]]
        for row, cosine in zip(rows, clip_cosines(all_images, args.target_prompt, args.clip_model)):
            row["clip_cosine"] = cosine
            row["diagnostic_reward"] = 3.0 * cosine + row["ssim_gray"]
    baseline_row = rows[0]
    for row in rows:
        row["delta_ssim_gray"] = row["ssim_gray"] - baseline_row["ssim_gray"]
        if args.clip_model:
            row["delta_clip_cosine"] = row["clip_cosine"] - baseline_row["clip_cosine"]
            row["delta_diagnostic_reward"] = row["diagnostic_reward"] - baseline_row["diagnostic_reward"]
    with (args.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for kind in injection_kinds:
        kind_entries = {(scale, layer): entries[kind, scale, layer]
                        for scale in scales for layer in layers}
        kind_rows = [rows[0]] + [row for row in rows[1:] if row["feature"] == kind]
        grid_name = ("figure5_sweep.png" if len(injection_kinds) == 1
                     else f"figure5_{kind}.png")
        heatmap_name = ("score_heatmap.png" if len(injection_kinds) == 1
                        else f"score_heatmap_{kind}.png")
        save_sweep_grid(source_image, baseline, kind_entries, scales, layers,
                        args.out, filename=grid_name)
        save_score_heatmap(kind_rows, scales, layers, args.out,
                           bool(args.clip_model), filename=heatmap_name)
    if len(injection_kinds) == 2:
        save_paired_grid(source_image, baseline, entries, scales, layers, args.out)
    (args.out / "run.json").write_text(json.dumps({
        "source_prompt": args.source_prompt, "target_prompt": args.target_prompt,
        "source_image": str(args.image), "feature": args.feature,
        "scales": scales, "layers": layers, "weight": args.weight,
        "seed": args.seed, "cfg": args.cfg, "resolution": args.resolution,
        "clip_model": args.clip_model,
        "backbone": "camp-mask Infinity-2B (without CAMP routing)",
        "scope": "single-position feature-injection diagnostic; not full SAVAREdit",
    }, indent=2))
    print(f"Saved sweep figures and {args.out / 'scores.csv'}")


if __name__ == "__main__":
    main()
