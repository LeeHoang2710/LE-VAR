"""Training-free localized image editing with Infinity's bitwise VAR backbone.

This module deliberately leaves the original generation path unchanged. The editor
replays source codes and keeps independent source/edited self-attention KV caches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from infinity.models.basic import CrossAttnBlock
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_


@dataclass(frozen=True)
class IMBARecord:
    image: Path
    mask: Path
    prompt: str
    object_type: str
    retain_object: bool


def load_imba_record(dataset_root: str | Path, index: int) -> IMBARecord:
    """Resolve one zero-based IMBA record, including its alternate mask if set."""
    root = Path(dataset_root)
    records = json.loads((root / 'data.json').read_text())
    record = records[index]
    stem = record.get('alter_mask') or Path(record['img_name']).stem
    image = root / 'images' / record['img_name']
    mask = root / 'masks' / f'{stem}.png'
    if not image.is_file() or not mask.is_file():
        raise FileNotFoundError(f'IMBA record {index}: missing {image} or {mask}')
    return IMBARecord(image, mask, record['target_text'], record['object'], bool(record['retain_object']))


def _cover_crop(image: Image.Image, height: int, width: int, *, is_mask: bool) -> Image.Image:
    """Match tools.run_infinity.transform's cover resize and center crop."""
    old_width, old_height = image.size
    if old_width / old_height <= width / height:
        resized_width = width
        resized_height = int(width / (old_width / old_height))
    else:
        resized_height = height
        resized_width = int((old_width / old_height) * height)
    resampling = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
    image = image.resize((resized_width, resized_height), resample=resampling)
    left = (resized_width - width) // 2
    top = (resized_height - height) // 2
    return image.crop((left, top, left + width, top + height))


def load_image_and_mask(record: IMBARecord, height: int, width: int, device: torch.device):
    image = _cover_crop(Image.open(record.image).convert('RGB'), height, width, is_mask=False)
    mask = _cover_crop(Image.open(record.mask).convert('L'), height, width, is_mask=True)
    image_tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(127.5).sub_(1).unsqueeze(0).to(device)
    stored_mask = torch.from_numpy(np.asarray(mask).copy()).float().to(device) > 0
    edit_mask = ~stored_mask if record.object_type == 'background' else stored_mask
    return image_tensor, edit_mask.float().unsqueeze(0).unsqueeze(0)


def mask_at_scale(edit_mask: torch.Tensor, height: int, width: int, expansion: float = 0.0) -> torch.Tensor:
    """Return B x (H*W) edit weights; the global first token is handled separately."""
    if height * width == 1:
        return torch.zeros(edit_mask.shape[0], 1, device=edit_mask.device, dtype=edit_mask.dtype)
    mask = F.interpolate(edit_mask, size=(height, width), mode='nearest')
    if expansion > 0:
        radius = round(expansion * min(height, width))
        if radius:
            mask = F.max_pool2d(mask, 2 * radius + 1, stride=1, padding=radius)
    return mask.flatten(1)


class LEVARController:
    """Keeps source and edited KV histories separate during scale-wise replay."""

    def __init__(self, model, null_ca_kv, edit_ca_kv, retain_object: bool):
        self.modules = [b.sa for b in model.unregistered_blocks if isinstance(b, CrossAttnBlock)]
        self.blocks = [b for b in model.unregistered_blocks if isinstance(b, CrossAttnBlock)]
        if len(self.modules) != len(model.unregistered_blocks):
            raise ValueError('LE-VAR requires a text-conditioned Infinity with CrossAttnBlock at every layer')
        self.null_ca_kv = null_ca_kv
        self.edit_ca_kv = edit_ca_kv
        self.retain_object = retain_object
        self.source_cache = {}
        self.edited_cache = {}
        self.mode = None
        self.query_mask = None
        self.key_mask = None
        self.retain_weight = 0.0
        for block in self.blocks:
            block.levar_controller = self
            block.sa.levar_controller = self
            block.sa.kv_caching(True)

    def _swap(self, cache):
        for sa in self.modules:
            sa.cached_k, sa.cached_v = cache.get(sa, (None, None))

    def source_step(self):
        self.mode = 'source'
        self._swap(self.source_cache)

    def finish_source(self):
        self.source_cache = {sa: (sa.cached_k, sa.cached_v) for sa in self.modules}

    def edit_step(self, query_mask: torch.Tensor, key_mask: torch.Tensor, scale_index: int, num_scales: int):
        self.mode = 'edit'
        self.query_mask = query_mask
        self.key_mask = key_mask
        self.retain_weight = (1 - scale_index / max(1, num_scales - 1)) * 0.5 if self.retain_object else 0.0
        self._swap(self.edited_cache)

    def finish_edit(self):
        self.edited_cache = {sa: (sa.cached_k, sa.cached_v) for sa in self.modules}

    def close(self):
        for block in self.blocks:
            block.levar_controller = None
            block.sa.levar_controller = None
            block.sa.kv_caching(False)
        self.mode = None

    def visual_attention(self, module, q, edited_k, edited_v):
        """Query-wise preserve/background attention and mixed-context target attention."""
        source_k, source_v = self.source_cache[module]
        if module.using_flash:
            q, edited_k, edited_v = (x.transpose(1, 2) for x in (q, edited_k, edited_v))
            source_k, source_v = source_k.transpose(1, 2), source_v.transpose(1, 2)
        batch, _, length, _ = q.shape
        keys = edited_k.shape[-2]
        if source_k.shape[-2] != keys or self.key_mask.shape != (batch, keys):
            raise ValueError('Source and edited KV caches or scale masks are misaligned')
        q = q.to(edited_v.dtype)
        source_k, source_v = source_k.to(edited_v.dtype), source_v.to(edited_v.dtype)
        edited_k = edited_k.to(edited_v.dtype)
        key_mask = (self.key_mask > 0.5)[:, None, :, None]
        mixed_k = torch.where(key_mask, edited_k, source_k)
        mixed_v = torch.where(key_mask, edited_v, source_v)
        background = (~key_mask.squeeze(-1)).unsqueeze(2)
        has_background = background.any(dim=-1, keepdim=True)
        background = torch.where(has_background, background, torch.ones_like(background))
        out_bg = F.scaled_dot_product_attention(q, source_k, source_v, attn_mask=background, dropout_p=0, scale=module.scale)
        out_edit = F.scaled_dot_product_attention(q, mixed_k, mixed_v, dropout_p=0, scale=module.scale)
        if self.retain_weight:
            out_source = F.scaled_dot_product_attention(q, source_k, source_v, dropout_p=0, scale=module.scale)
            out_edit = out_edit.lerp(out_source, self.retain_weight)
        weight = self.query_mask[:, None, :, None].to(out_bg.dtype)
        out = out_bg.lerp(out_edit, weight)
        return out.transpose(1, 2).reshape(batch, length, -1)


def _project_text(model, text_condition):
    compact, _, offsets, max_length = text_condition
    compact = model.text_norm(compact)
    pooled = model.text_proj_for_sos((compact, offsets, max_length))
    kv = (model.text_proj_for_ca(compact), offsets, max_length)
    return pooled, kv


def _next_stage(model, vae, summed_codes, next_shape, patchify):
    stage = F.interpolate(summed_codes, size=next_shape, mode=vae.quantizer.z_interplote_up).squeeze(-3)
    if patchify:
        stage = F.pixel_unshuffle(stage, 2)
    stage = stage.flatten(2).transpose(1, 2)
    return model.word_embed(model.norm0_ve(stage))


@torch.no_grad()
def edit_image(model, vae, image: torch.Tensor, edit_mask: torch.Tensor, scale_schedule,
               null_text_condition, edit_text_condition, *, retain_object=False,
               expansion=0.05, top_k=900, top_p=0.97, temperature=1.0, seed=None,
               first_scale='edit'):
    """Return edited image and merged bit indices for a single image (batch size 1).

    The image must be in [-1, 1] and edit_mask is 1 inside the desired edit zone.
    No CFG or learned parameters are introduced. Model and VAE must be in eval mode.
    """
    if not model.t2i or not model.use_bit_label or image.shape[0] != 1 or edit_mask.shape[0] != 1:
        raise ValueError('LE-VAR currently supports one text-conditioned bitwise image at a time')
    if temperature <= 0 or expansion < 0:
        raise ValueError('temperature must be positive and expansion nonnegative')
    if first_scale not in ('source', 'edit'):
        raise ValueError("first_scale must be 'source' or 'edit'")
    if not model.add_lvl_embeding_only_first_block:
        raise ValueError('LE-VAR requires add_lvl_embeding_only_first_block=1')
    if any(t != 1 for t, _, _ in scale_schedule):
        raise ValueError('LE-VAR currently supports image (T=1) scale schedules')
    if model.training or vae.training:
        raise ValueError('Set Infinity and the VAE to eval() before editing')
    vae_schedule = [(t, h * (2 if model.apply_spatial_patchify else 1), w * (2 if model.apply_spatial_patchify else 1)) for t, h, w in scale_schedule]
    _, _, _, source_bits, _, _ = vae.encode(image, scale_schedule=vae_schedule)
    if len(source_bits) != len(scale_schedule):
        raise ValueError('Tokenizer returned an unexpected number of scales')
    null_cond, null_kv = _project_text(model, null_text_condition)
    edit_cond, edit_kv = _project_text(model, edit_text_condition)
    # Match Infinity's inference path: shared AdaLN parameters stay in fp32
    # even when the outer editing loop runs under bf16 autocast.
    with torch.amp.autocast('cuda', enabled=False):
        null_ada = model.shared_ada_lin(null_cond.float()).float().contiguous()
        edit_ada = model.shared_ada_lin(edit_cond.float()).float().contiguous()
    source_stage = null_cond.unsqueeze(1) + model.pos_start
    edited_stage = (edit_cond.unsqueeze(1) + model.pos_start) if first_scale == 'edit' else source_stage.clone()
    source_sum = edited_sum = None
    mask_history = []
    merged_bits = []
    rng = torch.Generator(device=image.device)
    if seed is not None:
        rng.manual_seed(seed)
    controller = LEVARController(model, null_kv, edit_kv, retain_object)
    try:
        for scale_index, (_, height, width) in enumerate(scale_schedule):
            source_code = source_bits[scale_index]
            if source_code.shape[0] != 1 or source_code.ndim != 5:
                raise ValueError('Expected source bit codes shaped [1, 1, H, W, D]')
            mask = mask_at_scale(edit_mask, height, width, expansion if scale_index else 0)
            if scale_index == 0:
                # R1 has one global visual token; selecting R1' affects the whole
                # coarse code, so its visual and code masks must both be edited.
                if first_scale == 'edit':
                    mask = torch.ones_like(mask)
                code_mask = mask.new_full(
                    (1, vae_schedule[scale_index][1] * vae_schedule[scale_index][2]),
                    float(first_scale == 'edit'),
                )
            elif model.apply_spatial_patchify:
                code_mask = mask_at_scale(edit_mask, vae_schedule[scale_index][1], vae_schedule[scale_index][2], expansion if scale_index else 0)
            else:
                code_mask = mask
            mask_history.append(mask)
            key_mask = torch.cat(mask_history, dim=1)

            controller.source_step()
            source_hidden = model.add_lvl_embeding(source_stage.clone(), scale_index, scale_schedule)
            for block in model.unregistered_blocks:
                source_hidden = block(source_hidden, null_ada, null_kv, None, scale_schedule=scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=scale_index)
            controller.finish_source()

            controller.edit_step(mask, key_mask, scale_index, len(scale_schedule))
            edited_hidden = model.add_lvl_embeding(edited_stage.clone(), scale_index, scale_schedule)
            spatial_ada = null_ada.lerp(edit_ada, mask[:, :, None, None].to(null_ada.dtype))
            for block in model.unregistered_blocks:
                edited_hidden = block(edited_hidden, spatial_ada, edit_kv, None, scale_schedule=scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=scale_index)
            controller.finish_edit()

            spatial_cond = null_cond.float().unsqueeze(1).lerp(
                edit_cond.float().unsqueeze(1), mask.unsqueeze(-1).float()
            )
            logits = model.get_logits(edited_hidden, spatial_cond).div(temperature).reshape(1, height * width, -1, 2)
            sampled = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                logits.reshape(1, -1, 2), top_k=min(top_k, 2), top_p=top_p, rng=rng, num_samples=1
            )[:, :, 0].reshape(1, height, width, -1)
            if model.apply_spatial_patchify:
                sampled = F.pixel_shuffle(sampled.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            sampled = sampled.unsqueeze(1)
            if sampled.shape != source_code.shape:
                raise ValueError(f'Sampled bits {sampled.shape} do not match source bits {source_code.shape}')
            merged = torch.where(code_mask.reshape(1, 1, *source_code.shape[2:4], 1).bool(), sampled, source_code)
            merged_bits.append(merged)

            source_codes = vae.quantizer.lfq.indices_to_codes(source_code, label_type='bit_label')
            merged_codes = vae.quantizer.lfq.indices_to_codes(merged, label_type='bit_label')
            target_shape = vae_schedule[-1]
            source_up = F.interpolate(source_codes, size=target_shape, mode=vae.quantizer.z_interplote_up)
            edited_up = F.interpolate(merged_codes, size=target_shape, mode=vae.quantizer.z_interplote_up)
            source_sum = source_up if source_sum is None else source_sum + source_up
            edited_sum = edited_up if edited_sum is None else edited_sum + edited_up
            if scale_index + 1 < len(scale_schedule):
                next_shape = vae_schedule[scale_index + 1]
                source_stage = _next_stage(model, vae, source_sum, next_shape, model.apply_spatial_patchify)
                edited_stage = _next_stage(model, vae, edited_sum, next_shape, model.apply_spatial_patchify)
        result = vae.decode(edited_sum.squeeze(-3))
        return result, merged_bits
    finally:
        controller.close()
