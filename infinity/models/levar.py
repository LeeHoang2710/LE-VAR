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
from infinity.models.camp_mask import (
    aggregate_attention, area_coverage, area_mask, camp_lambda_at, camp_posterior,
)
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_


@dataclass(frozen=True)
class IMBARecord:
    image: Path
    mask: Path
    prompt: str
    object_type: str
    retain_object: bool
    object_prompt: str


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
    return IMBARecord(image, mask, record['target_text'], record['object'],
                      bool(record['retain_object']), record.get('object_prompt') or record['target_text'])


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
    # The file always marks the source object. Background edits invert it later,
    # while source-object retention must still use the original object region.
    return image_tensor, stored_mask.float().unsqueeze(0).unsqueeze(0)


def load_binary_mask(path: str | Path, height: int, width: int, device: torch.device):
    """Load a user edit canvas with the same spatial crop as the source image."""
    mask = _cover_crop(Image.open(path).convert('L'), height, width, is_mask=True)
    return torch.from_numpy((np.asarray(mask) > 0).copy()).to(device).float()[None, None]


def mask_at_scale(edit_mask: torch.Tensor, height: int, width: int,
                  *, fully_inside: bool = False) -> torch.Tensor:
    """Project a mask; background edits require nearly full cell coverage."""
    if height * width == 1:
        return torch.zeros(edit_mask.shape[0], 1, device=edit_mask.device, dtype=edit_mask.dtype)
    if fully_inside:
        return (F.adaptive_avg_pool2d(edit_mask, (height, width)) > 0.99).float().flatten(1)
    return F.adaptive_max_pool2d(edit_mask, (height, width)).flatten(1)


def expand_mask(mask: torch.Tensor, fraction: float) -> torch.Tensor:
    """Dilate by a fraction of the source object's equivalent square width."""
    if fraction <= 0:
        return mask
    radius = max(1, round(mask.sum().sqrt().item() * fraction))
    return F.max_pool2d(mask, 2 * radius + 1, stride=1, padding=radius)


class LEVARController:
    """Keeps source and edited KV histories separate during scale-wise replay."""

    def __init__(self, model, null_ca_kv, edit_ca_kv, retain_object: bool,
                 object_token_indices=(), retain_start_scale=2, retain_start_layer=None,
                 retain_weight=0.6, retain_mode='hard', match_threshold=0.35,
                 match_temperature=0.07, mask_refinement=True, saliency_layers=4):
        self.modules = [b.sa for b in model.unregistered_blocks if isinstance(b, CrossAttnBlock)]
        self.blocks = [b for b in model.unregistered_blocks if isinstance(b, CrossAttnBlock)]
        if len(self.modules) != len(model.unregistered_blocks):
            raise ValueError('LE-VAR requires a text-conditioned Infinity with CrossAttnBlock at every layer')
        self.null_ca_kv = null_ca_kv
        self.edit_ca_kv = edit_ca_kv
        self.retain_object = retain_object
        self.object_token_indices = tuple(object_token_indices)
        self.retain_start_scale = retain_start_scale
        self.retain_start_layer = len(self.blocks) // 2 if retain_start_layer is None else retain_start_layer
        self.configured_retain_weight = retain_weight
        self.retain_mode = retain_mode
        self.match_threshold = match_threshold
        self.match_temperature = match_temperature
        self.mask_refinement = mask_refinement
        self.saliency_blocks = set(self.blocks[-saliency_layers:]) if saliency_layers else set()
        self.block_index = {block.sa: i for i, block in enumerate(self.blocks)}
        self.source_cache = {}
        self.edited_cache = {}
        self.mode = None
        self.query_mask = None
        self.key_mask = None
        self.source_object_key_mask = None
        self.source_preserve_key_mask = None
        self.retain_weight = 0.0
        self.saliency_maps = []
        self.collect_saliency = False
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

    def probe_step(self):
        """Run a target-prompt probe on the source prefix.

        Self-attention follows the source trajectory; cross-attention uses the
        target text passed by the caller. The probe collects attention for CAMP
        but does not modify the edited trajectory.
        """
        self.mode = 'probe'
        self.saliency_maps = []
        self._swap(self.source_cache)

    def restore_source(self):
        """Restore the source KV cache after a probe appended its own keys."""
        self._swap(self.source_cache)

    def edit_step(self, query_mask: torch.Tensor, key_mask: torch.Tensor,
                  source_object_key_mask: torch.Tensor,
                  source_preserve_key_mask: torch.Tensor, scale_index: int):
        self.mode = 'edit'
        self.query_mask = query_mask
        self.key_mask = key_mask
        self.source_object_key_mask = source_object_key_mask
        self.source_preserve_key_mask = source_preserve_key_mask
        self.retain_weight = (self.configured_retain_weight if self.retain_object
                              and scale_index >= self.retain_start_scale else 0.0)
        self.saliency_maps = []
        self._swap(self.edited_cache)

    def finish_edit(self):
        self.edited_cache = {sa: (sa.cached_k, sa.cached_v) for sa in self.modules}

    def close(self):
        for block in self.blocks:
            block.levar_controller = None
            block.sa.levar_controller = None
            block.sa.kv_caching(False)
        self.mode = None

    def observe_text_attention(self, block, query):
        """Collect target-object cross-attention mass for the next VAR scale."""
        if not self.collect_saliency or block not in self.saliency_blocks or not self.object_token_indices:
            return
        ca = block.ca
        compact = self.edit_ca_kv[0]
        indices = [i for i in self.object_token_indices if i < compact.shape[0]]
        if not indices:
            return
        q = ca.mat_q(query).reshape(1, -1, ca.num_heads, ca.head_dim).transpose(1, 2)
        k = F.linear(compact, ca.mat_kv.weight[:ca.embed_dim]).reshape(-1, ca.num_heads, ca.head_dim)
        k = k.permute(1, 2, 0)
        scores = (q.float() @ k.float()) * ca.scale
        mass = scores.softmax(dim=-1)[..., indices].sum(dim=-1).mean(dim=1)
        self.saliency_maps.append(mass.reshape(1, 1, -1))

    def target_saliency(self, height: int, width: int):
        if not self.saliency_maps:
            return None
        return torch.stack(self.saliency_maps).mean(dim=0).reshape(1, 1, height, width)

    def _source_match_weight(self, q, source_object_k):
        """Confidence that each edited query matches some source-object key."""
        q_unit = F.normalize(q.float(), dim=-1)
        k_unit = F.normalize(source_object_k.float(), dim=-1)
        best = []
        # Avoid a full 1M-scale query-by-source attention matrix in fp32.
        for part in q_unit.split(256, dim=-2):
            best.append((part @ k_unit.transpose(-2, -1)).amax(dim=-1, keepdim=True))
        similarity = torch.cat(best, dim=-2)
        return torch.sigmoid((similarity - self.match_threshold) / self.match_temperature)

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
        background = (self.source_preserve_key_mask > 0.5)[:, None, None, :]
        has_background = background.any(dim=-1, keepdim=True)
        background = torch.where(has_background, background, torch.ones_like(background))
        out_bg = F.scaled_dot_product_attention(q, source_k, source_v, attn_mask=background, dropout_p=0, scale=module.scale)
        out_edit = F.scaled_dot_product_attention(q, mixed_k, mixed_v, dropout_p=0, scale=module.scale)
        if self.retain_weight and self.block_index[module] >= self.retain_start_layer:
            object_indices = torch.where(self.source_object_key_mask[0] > 0.5)[0]
            if object_indices.numel():
                object_k = source_k.index_select(-2, object_indices)
                object_v = source_v.index_select(-2, object_indices)
                out_object = F.scaled_dot_product_attention(
                    q, object_k, object_v, dropout_p=0, scale=module.scale
                )
                if self.retain_mode == 'matched':
                    strength = self._source_match_weight(q, object_k).to(out_edit.dtype)
                    strength = strength * self.retain_weight
                else:
                    strength = self.retain_weight
                out_edit = out_edit.lerp(out_object, strength)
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
def edit_image(model, vae, image: torch.Tensor, source_object_mask: torch.Tensor, scale_schedule,
               null_text_condition, edit_text_condition, *, retain_object=False,
               object_type='foreground', object_token_indices=(), edit_canvas=None,
               target_mask_scale=0.1,
               target_mask_envelope=0.25, mask_refinement=True, mask_threshold=0.45,
               mask_refine_start_scale=3, target_mask_update='union',
               mask_mode='camp', camp_lambda=2.0, camp_evidence_start_scale=2,
               camp_evidence_aggregation='mean', camp_prior_floor=0.2,
               camp_probe_scale=3,
               identity_scales=2, retain_start_scale=2, retain_start_layer=None,
               retain_weight=0.6, retain_mode='hard', match_threshold=0.35,
               match_temperature=0.07, composition='discrete', pixel_composite=False,
               composite_margin_pixels=8, pixel_feather_pixels=8,
               top_k=900, top_p=0.97, temperature=1.0, seed=None):
    """Return an edited image and sampled bit labels for one source image.

    The image must be in [-1, 1]; source_object_mask marks the original object.
    The optional residual composition path may have no equivalent discrete bit sequence.
    No CFG or learned parameters are introduced. Model and VAE must be in eval mode.

    ``mask_mode='camp'`` (default) builds a per-scale Cross-Attention Mask
    Posterior from the user edit mask (prior) and a target-prompt
    cross-attention probe on the source prefix (evidence). ``mask_mode='legacy'``
    keeps the original grow-only saliency refinement for comparison.
    """
    if not model.t2i or not model.use_bit_label or image.shape[0] != 1 or source_object_mask.shape[0] != 1:
        raise ValueError('LE-VAR currently supports one text-conditioned bitwise image at a time')
    if temperature <= 0 or target_mask_scale < 0 or target_mask_envelope < target_mask_scale:
        raise ValueError('temperature must be positive and target mask envelope must cover its seed')
    if not 0 < mask_threshold < 1 or not 0 <= retain_weight <= 1:
        raise ValueError('mask_threshold must be in (0,1), retain_weight in [0,1]')
    if target_mask_update not in ('replace', 'union'):
        raise ValueError('target_mask_update must be replace or union')
    if mask_mode not in ('legacy', 'camp'):
        raise ValueError("mask_mode must be 'legacy' or 'camp'")
    if camp_lambda < 0 or camp_evidence_start_scale < 0:
        raise ValueError('camp_lambda and camp_evidence_start_scale must be nonnegative')
    if camp_evidence_aggregation not in ('mean', 'last'):
        raise ValueError("camp_evidence_aggregation must be 'mean' or 'last'")
    if not 0 <= camp_prior_floor < 0.5:
        raise ValueError('camp_prior_floor must be in [0, 0.5)')
    if not isinstance(camp_probe_scale, int) or not 0 <= camp_probe_scale < len(scale_schedule):
        raise ValueError('camp_probe_scale must be a valid scale index')
    if mask_mode == 'camp' and pixel_composite:
        raise ValueError('pixel_composite is only supported with mask_mode=legacy')
    if retain_mode not in ('matched', 'hard') or match_temperature <= 0:
        raise ValueError('retain_mode must be matched or hard, and match_temperature must be positive')
    if composition not in ('residual', 'discrete'):
        raise ValueError('composition must be residual or discrete')
    if min(composite_margin_pixels, pixel_feather_pixels) < 0:
        raise ValueError('composite margin and feather pixels must be nonnegative')
    if not isinstance(identity_scales, int) or not 1 <= identity_scales <= len(scale_schedule):
        raise ValueError('identity_scales must be between 1 and the number of scales')
    if object_type not in ('foreground', 'background', 'object'):
        raise ValueError('object_type must be foreground, background, or object')
    if not model.add_lvl_embeding_only_first_block:
        raise ValueError('LE-VAR requires add_lvl_embeding_only_first_block=1')
    if any(t != 1 for t, _, _ in scale_schedule):
        raise ValueError('LE-VAR currently supports image (T=1) scale schedules')
    if scale_schedule[0][1:] != (1, 1):
        raise ValueError('LE-VAR requires a single global token at the first scale')
    if model.training or vae.training:
        raise ValueError('Set Infinity and the VAE to eval() before editing')
    source_object_mask = (source_object_mask > 0.5).float()
    if edit_canvas is not None:
        if edit_canvas.shape != source_object_mask.shape:
            raise ValueError('edit_canvas must have the same shape as source_object_mask')
        if object_type == 'background':
            raise ValueError('edit_canvas is only used for foreground or object edits')
        edit_canvas = (edit_canvas > 0.5).float()
    source_edit_mask = 1 - source_object_mask if object_type == 'background' else source_object_mask
    # Source-object retention is a foreground/object mechanism. A background
    # edit protects the object and writes the background, so disable retain.
    effective_retain = retain_object and object_type != 'background'
    # The envelope is the edit canvas. Pixel values outside it are restored exactly.
    # A moving object needs room for both its old and new silhouettes.
    target_seed = (source_edit_mask if object_type == 'background'
                   else expand_mask(source_object_mask, target_mask_scale))
    target_envelope = (source_edit_mask if object_type == 'background'
                       else expand_mask(source_object_mask, target_mask_envelope))
    if edit_canvas is not None:
        target_envelope = torch.maximum(target_envelope, edit_canvas)
    target_mask = target_seed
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
    edited_stage = source_stage.clone()
    source_sum = edited_sum = None
    write_mask_history = []
    source_object_history = []
    preserve_key_history = []
    attention_history = []
    output_bits = []
    rng = torch.Generator(device=image.device)
    if seed is not None:
        rng.manual_seed(seed)
    controller = LEVARController(
        model, null_kv, edit_kv, effective_retain, object_token_indices,
        retain_start_scale, retain_start_layer, retain_weight, retain_mode,
        match_threshold, match_temperature,
        mask_refinement and mask_mode == 'legacy' and object_type != 'background',
    )
    try:
        for scale_index, (_, height, width) in enumerate(scale_schedule):
            source_code = source_bits[scale_index]
            if source_code.shape[0] != 1 or source_code.ndim != 5:
                raise ValueError('Expected source bit codes shaped [1, 1, H, W, D]')
            if mask_mode == 'camp':
                # Prior: area coverage of the user edit mask in each cell. This
                # avoids the max-pool over-coverage that makes a 5% mask fully
                # editable at coarse scales.
                prior = area_coverage(source_edit_mask, height, width)
                canvas = area_coverage(target_envelope, height, width)
                canvas_bin = (canvas > 0).float()
                # Evidence: target cross-attention collected at earlier scales
                # only, so the mask update is causal.
                evidence = aggregate_attention(
                    attention_history, height, width, canvas_bin,
                    camp_evidence_aggregation,
                )
                lam = camp_lambda_at(
                    scale_index, len(scale_schedule), camp_lambda,
                    camp_evidence_start_scale,
                    max(camp_evidence_start_scale, camp_probe_scale + 1),
                )
                if object_type == 'background':
                    lam = 0.0  # background edits use the user-mask prior only
                target_mask_s = camp_posterior(prior, evidence, canvas_bin, lam,
                                               camp_prior_floor)
                target_queries = (target_mask_s > 0.5).float()
                # The write region also includes the old object so its vacated
                # location can become background.
                write_mask = (torch.maximum(prior, target_mask_s) > 0.5).float()
                source_object_at_scale = area_mask(source_object_mask, height, width, 0.5)
                write_region = None
                if height * width == 1:
                    # The global token is always the source code and cannot
                    # resolve a mask. Keep the SOS key visible, as in the legacy
                    # mask_at_scale special case.
                    target_queries = torch.zeros_like(target_queries)
                    write_mask = torch.zeros_like(write_mask)
                    source_object_at_scale = torch.zeros_like(source_object_at_scale)
            else:
                # Target queries describe the new object. The write region also includes
                # the old object so its vacated location can become background.
                target_queries = mask_at_scale(target_mask, height, width,
                                               fully_inside=object_type == 'background')
                write_region = torch.maximum(source_edit_mask, target_mask)
                write_mask = mask_at_scale(write_region, height, width,
                                           fully_inside=object_type == 'background')
                source_object_at_scale = mask_at_scale(source_object_mask, height, width)
            write_mask_history.append(write_mask)
            source_object_history.append(source_object_at_scale)
            # Stable CPAM-style background attention excludes every writable key.
            preserve_key_history.append(1 - write_mask)
            key_mask = torch.cat(write_mask_history, dim=1)
            source_object_key_mask = torch.cat(source_object_history, dim=1)
            source_preserve_key_mask = torch.cat(preserve_key_history, dim=1)

            controller.source_step()
            source_hidden = model.add_lvl_embeding(source_stage.clone(), scale_index, scale_schedule)
            for block in model.unregistered_blocks:
                source_hidden = block(source_hidden, null_ada, null_kv, None, scale_schedule=scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=scale_index)
            controller.finish_source()

            keep_source_scale = scale_index == 0 or (effective_retain and scale_index < identity_scales)
            if mask_mode == 'camp' and scale_index == camp_probe_scale and object_type != 'background':
                # Target-prompt probe on the source prefix. Cross-attention
                # uses the target text everywhere, so the evidence is not
                # restricted to the current mask. The probe does not modify the
                # edited trajectory or the source KV cache.
                controller.probe_step()
                controller.collect_saliency = True
                probe_hidden = model.add_lvl_embeding(source_stage.clone(), scale_index, scale_schedule)
                for block in model.unregistered_blocks:
                    probe_hidden = block(probe_hidden, edit_ada, edit_kv, None,
                                         scale_schedule=scale_schedule,
                                         rope2d_freqs_grid=model.rope2d_freqs_grid,
                                         scale_ind=scale_index)
                probe_map = controller.target_saliency(height, width)
                if probe_map is not None:
                    attention_history.append(probe_map)
                controller.restore_source()
                controller.collect_saliency = False

            controller.edit_step(target_queries, key_mask, source_object_key_mask,
                                 source_preserve_key_mask, scale_index)
            if mask_mode == 'camp':
                # The edited pass does not collect CAMP evidence; the probe
                # above is the evidence source.
                controller.collect_saliency = False
            else:
                controller.collect_saliency = (controller.mask_refinement
                                               and not keep_source_scale
                                               and mask_refine_start_scale <= scale_index < len(scale_schedule) - 1)
            edited_hidden = model.add_lvl_embeding(edited_stage.clone(), scale_index, scale_schedule)
            spatial_ada = null_ada.lerp(edit_ada, target_queries[:, :, None, None].to(null_ada.dtype))
            for block in model.unregistered_blocks:
                edited_hidden = block(edited_hidden, spatial_ada, edit_kv, None, scale_schedule=scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=scale_index)
            controller.finish_edit()

            # A retained source scale must also have an identical KV prefix.
            if keep_source_scale:
                controller.edited_cache = controller.source_cache.copy()

            # Legacy grow-only refinement. CAMP computes a per-scale posterior
            # instead, so this branch is skipped in camp mode.
            if mask_mode == 'legacy' and scale_index >= mask_refine_start_scale and scale_index + 1 < len(scale_schedule):
                saliency = controller.target_saliency(height, width)
                if saliency is not None:
                    saliency = F.interpolate(saliency, size=target_mask.shape[-2:],
                                             mode='bilinear', align_corners=False)
                    envelope_scores = saliency.masked_fill(target_envelope < 0.5, float('-inf'))
                    peak = envelope_scores.amax(dim=(-2, -1), keepdim=True)
                    floor = saliency.masked_fill(target_envelope < 0.5, float('inf')).amin(
                        dim=(-2, -1), keepdim=True)
                    if (peak - floor).item() > 1e-6:
                        normalized = (saliency - floor) / (peak - floor)
                        proposal = (normalized >= mask_threshold).float() * target_envelope
                        if proposal.any():
                            target_mask = (torch.maximum(target_mask, proposal)
                                           if target_mask_update == 'union' else proposal)

            target_shape = vae_schedule[-1]
            source_codes = vae.quantizer.lfq.indices_to_codes(source_code, label_type='bit_label')
            source_up = F.interpolate(source_codes, size=target_shape, mode=vae.quantizer.z_interplote_up)
            if keep_source_scale:
                sampled = source_code
                edited_up = source_up
                output_code = source_code
            else:
                spatial_cond = null_cond.float().unsqueeze(1).lerp(
                    edit_cond.float().unsqueeze(1), target_queries.unsqueeze(-1).float()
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
                if composition == 'residual':
                    sampled_codes = vae.quantizer.lfq.indices_to_codes(sampled, label_type='bit_label')
                    sampled_up = F.interpolate(sampled_codes, size=target_shape,
                                               mode=vae.quantizer.z_interplote_up)
                    if mask_mode == 'camp':
                        gate = F.interpolate(
                            write_mask.reshape(1, 1, height, width).float(),
                            size=target_shape[-2:], mode='area',
                        )
                    else:
                        gate = F.interpolate(write_region, size=target_shape[-2:], mode='area')
                    gate = gate.unsqueeze(2).to(source_up.dtype)
                    edited_up = source_up + gate * (sampled_up - source_up)
                    output_code = sampled
                else:
                    code_height, code_width = source_code.shape[2:4]
                    if mask_mode == 'camp':
                        code_mask = write_mask
                        if (code_height, code_width) != (height, width):
                            code_mask = F.interpolate(
                                write_mask.reshape(1, 1, height, width).float(),
                                size=(code_height, code_width), mode='nearest',
                            ).flatten(1)
                    else:
                        code_mask = mask_at_scale(write_region, code_height, code_width,
                                                  fully_inside=object_type == 'background')
                    merged = torch.where(code_mask.reshape(1, 1, code_height, code_width, 1).bool(),
                                         sampled, source_code)
                    merged_codes = vae.quantizer.lfq.indices_to_codes(merged, label_type='bit_label')
                    edited_up = F.interpolate(merged_codes, size=target_shape,
                                              mode=vae.quantizer.z_interplote_up)
                    output_code = merged
            output_bits.append(output_code)
            source_sum = source_up if source_sum is None else source_sum + source_up
            edited_sum = edited_up if edited_sum is None else edited_sum + edited_up
            if scale_index + 1 < len(scale_schedule):
                next_shape = vae_schedule[scale_index + 1]
                source_stage = _next_stage(model, vae, source_sum, next_shape, model.apply_spatial_patchify)
                edited_stage = _next_stage(model, vae, edited_sum, next_shape, model.apply_spatial_patchify)
        result = vae.decode(edited_sum.squeeze(-3)).float()
        if pixel_composite:
            # Optional exact exterior preservation; can introduce visible seams.
            final_write_region = torch.maximum(source_edit_mask, target_mask)
            if composite_margin_pixels:
                radius = composite_margin_pixels
                final_write_region = F.max_pool2d(final_write_region, 2 * radius + 1,
                                                  stride=1, padding=radius)
            canvas = target_envelope if object_type != 'background' else source_edit_mask
            final_write_region = final_write_region * canvas
            if pixel_feather_pixels:
                radius = pixel_feather_pixels
                alpha = F.avg_pool2d(final_write_region, 2 * radius + 1,
                                     stride=1, padding=radius) * final_write_region
            else:
                alpha = final_write_region
            image_fp32 = image.float()
            result = torch.where(final_write_region.bool(),
                                 image_fp32 + alpha * (result - image_fp32), image_fp32)
        return result, output_bits
    finally:
        controller.close()
