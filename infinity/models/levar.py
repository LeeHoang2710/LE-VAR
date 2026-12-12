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
    return IMBARecord(image, mask, record['target_text'], record['object'],
                      bool(record['retain_object']))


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
    # IMBA masks mark the requested region, which need not be a whole object.
    # Background edits invert that region in the editor.
    return image_tensor, stored_mask.float().unsqueeze(0).unsqueeze(0)


def load_binary_mask(path: str | Path, height: int, width: int, device: torch.device):
    """Load a user edit canvas with the same spatial crop as the source image."""
    mask = _cover_crop(Image.open(path).convert('L'), height, width, is_mask=True)
    return torch.from_numpy((np.asarray(mask) > 0).copy()).to(device).float()[None, None]


def mask_at_scale(edit_mask: torch.Tensor, height: int, width: int,
                  *, fully_inside: bool = False, min_coverage: float = 0.05) -> torch.Tensor:
    """Area-project masks without turning a cell on for one stray pixel."""
    if not 0 <= min_coverage < 1:
        raise ValueError('min_coverage must be in [0, 1)')
    if height * width == 1:
        return torch.zeros(edit_mask.shape[0], 1, device=edit_mask.device, dtype=edit_mask.dtype)
    if fully_inside:
        return (F.adaptive_avg_pool2d(edit_mask, (height, width)) > 0.99).float().flatten(1)
    return (F.adaptive_avg_pool2d(edit_mask, (height, width)) > min_coverage).float().flatten(1)


def expand_mask(mask: torch.Tensor, fraction: float) -> torch.Tensor:
    """Dilate by a fraction of the given mask's equivalent square width."""
    if fraction <= 0:
        return mask
    radius = max(1, round(mask.sum().sqrt().item() * fraction))
    return F.max_pool2d(mask, 2 * radius + 1, stride=1, padding=radius)


def coarse_canvas_from_mask(mask: torch.Tensor, margin_fraction: float) -> torch.Tensor:
    """Dilate a source mask by a fraction of the shorter image side."""
    if not 0 <= margin_fraction <= 0.5:
        raise ValueError('coarse canvas margin fraction must be in [0, 0.5]')
    mask = (mask > 0.5).float()
    if margin_fraction == 0:
        return mask
    radius = max(1, round(min(mask.shape[-2:]) * margin_fraction))
    mask = F.max_pool2d(mask, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return F.max_pool2d(mask, (2 * radius + 1, 1), stride=1, padding=(radius, 0))


class LEVARController:
    """Keeps source and edited KV histories separate during scale-wise replay."""

    def __init__(self, model, null_ca_kv, edit_ca_kv, retain_object: bool,
                 object_token_indices=(), retain_start_scale=4, retain_start_layer=None,
                 retain_weight=0.3, match_threshold=0.35,
                 match_temperature=0.07, saliency_layers=4,
                 saliency_block_indices=None, saliency_head_indices=None):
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
        self.match_threshold = match_threshold
        self.match_temperature = match_temperature
        if saliency_block_indices is None:
            saliency_block_indices = tuple(range(max(0, len(self.blocks) - saliency_layers), len(self.blocks)))
        else:
            saliency_block_indices = tuple(saliency_block_indices)
        if not saliency_block_indices or len(set(saliency_block_indices)) != len(saliency_block_indices):
            raise ValueError('saliency blocks must contain distinct block indices')
        if any(not isinstance(i, int) or not 0 <= i < len(self.blocks) for i in saliency_block_indices):
            raise ValueError('saliency block index is outside the model depth')
        num_heads = self.blocks[0].ca.num_heads
        if any(block.ca.num_heads != num_heads for block in self.blocks):
            raise ValueError('saliency head selection requires the same head count in every block')
        if saliency_head_indices is None:
            saliency_head_indices = tuple(range(num_heads))
        else:
            saliency_head_indices = tuple(saliency_head_indices)
        if not saliency_head_indices or len(set(saliency_head_indices)) != len(saliency_head_indices):
            raise ValueError('saliency heads must contain distinct head indices')
        if any(not isinstance(i, int) or not 0 <= i < num_heads for i in saliency_head_indices):
            raise ValueError('saliency head index is outside the model head count')
        self.saliency_blocks = {self.blocks[i] for i in saliency_block_indices}
        self.saliency_head_indices = saliency_head_indices
        self.block_index = {block.sa: i for i, block in enumerate(self.blocks)}
        self.block_position = {block: i for i, block in enumerate(self.blocks)}
        self.source_cache = {}
        self.edited_cache = {}
        self.mode = None
        self.query_mask = None
        self.retain_query_mask = None
        self.key_mask = None
        self.source_object_key_mask = None
        self.source_preserve_key_mask = None
        self.retain_weight = 0.0
        self.record_retain_gate = False
        self.retain_gate_by_layer = {}
        self.match_probe_blocks = frozenset()
        self.match_probe_scales = frozenset()
        self.match_probe_maps = {}
        self.match_probe_scale = None
        self.saliency_maps = []
        self.probe_block_maps = {}
        self.selected_token_indices = None
        self.visual_affinity = None
        self.collect_saliency = False
        self.collect_block_maps = False
        self.probe_anchor = None
        self.probe_envelope = None
        self.probe_ca_kv = None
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

    def edit_step(self, query_mask: torch.Tensor, key_mask: torch.Tensor,
                  source_object_key_mask: torch.Tensor,
                  source_preserve_key_mask: torch.Tensor, scale_index: int,
                  retain_weight_override=None, retain_query_mask=None):
        self.mode = 'edit'
        self.query_mask = query_mask
        self.retain_query_mask = retain_query_mask
        self.key_mask = key_mask
        self.source_object_key_mask = source_object_key_mask
        self.source_preserve_key_mask = source_preserve_key_mask
        self.retain_weight = (self.configured_retain_weight if self.retain_object
                              and scale_index >= self.retain_start_scale else 0.0)
        if retain_weight_override is not None:
            self.retain_weight = retain_weight_override
        self.retain_gate_by_layer = {}
        self.match_probe_maps = {}
        self.match_probe_scale = scale_index + 1
        self.saliency_maps = []
        self._swap(self.edited_cache)

    def finish_edit(self):
        self.edited_cache = {sa: (sa.cached_k, sa.cached_v) for sa in self.modules}

    def probe_step(self, anchor, envelope, ca_kv, collect_saliency, collect_block_maps=False):
        """Use edited history temporarily; probe KV must never enter generation."""
        self.mode = 'probe'
        self.saliency_maps = []
        self.probe_block_maps = {}
        self.selected_token_indices = None
        self.visual_affinity = None
        self.collect_saliency = collect_saliency
        self.collect_block_maps = collect_block_maps
        self.probe_anchor = anchor.bool()
        self.probe_envelope = envelope.bool()
        self.probe_ca_kv = ca_kv
        self._swap(self.edited_cache)

    def finish_probe(self):
        self._swap(self.edited_cache)
        self.collect_saliency = False
        self.collect_block_maps = False
        self.probe_block_maps = {}
        self.selected_token_indices = None
        self.probe_anchor = None
        self.probe_envelope = None
        self.probe_ca_kv = None
        self.mode = None

    def close(self):
        for block in self.blocks:
            block.levar_controller = None
            block.sa.levar_controller = None
            block.sa.kv_caching(False)
        self.mode = None

    def observe_text_attention(self, block, query):
        """Collect target-prompt token maps for the current scale probe."""
        if (not self.collect_saliency or not self.object_token_indices
                or (block not in self.saliency_blocks and not self.collect_block_maps)):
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
        probabilities = scores.softmax(dim=-1)
        if self.collect_block_maps:
            self.probe_block_maps[self.block_position[block]] = (
                probabilities[..., indices].mean(dim=1).transpose(1, 2))
        if block in self.saliency_blocks:
            if len(self.saliency_head_indices) != ca.num_heads:
                heads = torch.tensor(self.saliency_head_indices, device=scores.device)
                probabilities = probabilities.index_select(1, heads)
            mass = probabilities[..., indices].mean(dim=1).transpose(1, 2)
            self.saliency_maps.append(mass)

    def target_saliency(self, height: int, width: int):
        if not self.saliency_maps:
            return None
        token_maps = torch.stack(self.saliency_maps).mean(dim=0)
        regions = (self.probe_anchor, self.probe_envelope)
        scores_by_region = []
        for region in regions:
            if region is not None and region.any() and (~region).any():
                inside = token_maps[..., region[0]].mean(-1)
                outside = token_maps[..., ~region[0]].mean(-1)
                scores_by_region.append(inside - outside)
        if scores_by_region:
            scores = torch.stack(scores_by_region).amax(0)
            if scores.max() <= 0:
                if self.collect_block_maps:
                    self.selected_token_indices = torch.arange(token_maps.shape[1], device=token_maps.device)
                return None
            selected = scores.topk(min(2, scores.shape[-1]), dim=-1).indices[0]
            saliency = token_maps[:, selected].mean(dim=1).reshape(1, 1, height, width)
        else:
            selected = torch.arange(token_maps.shape[1], device=token_maps.device)
            saliency = token_maps.mean(dim=1).reshape(1, 1, height, width)
        self.selected_token_indices = selected
        if self.visual_affinity is not None:
            neighbors = [torch.roll(saliency, shifts=shift, dims=(-2, -1))
                         for shift in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))]
            propagated = (torch.cat(neighbors, dim=1) * self.visual_affinity).sum(1, keepdim=True)
            saliency = 0.5 * saliency + 0.5 * propagated
        return saliency

    def block_attention_maps(self, height: int, width: int):
        """Raw maps for all blocks using the same prompt-token selection as A_k."""
        if self.selected_token_indices is None or len(self.probe_block_maps) != len(self.blocks):
            return None
        return torch.cat([
            self.probe_block_maps[i][:, self.selected_token_indices].mean(dim=1)
            .reshape(1, height, width)
            for i in range(len(self.blocks))
        ], dim=0)

    def observe_visual_affinity(self, module, q, k, schedule, scale_index):
        """Five-neighbor self-attention affinity without a dense spatial matrix."""
        if not self.collect_saliency or module is not self.modules[-1] or schedule is None:
            return
        _, height, width = schedule[scale_index]
        if height * width < 2:
            return
        if module.using_flash:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        length = height * width
        q = q.float().reshape(1, module.num_heads, height, width, -1)
        k = k[..., -length:, :].float().reshape_as(q)
        ys = torch.arange(height, device=q.device)[:, None]
        xs = torch.arange(width, device=q.device)[None, :]
        scores = []
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            neighbor = torch.roll(k, shifts=(dy, dx), dims=(2, 3))
            score = (q * neighbor).sum(-1).mean(1) * module.scale
            valid = ((ys - dy >= 0) & (ys - dy < height) &
                     (xs - dx >= 0) & (xs - dx < width))
            scores.append(score.masked_fill(~valid, -1e4))
        self.visual_affinity = torch.stack(scores, dim=1).softmax(dim=1)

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

    def _record_match_probe(self, module, q, source_k):
        """Measure current-scale source matches without changing attention output."""
        block = self.block_index[module]
        if (self.match_probe_scale not in self.match_probe_scales
                or block not in self.match_probe_blocks):
            return
        length = q.shape[-2]
        if length > 1024:
            raise ValueError('Match probe is limited to scales with at most 1024 tokens')
        if source_k.shape[-2] < length:
            raise ValueError('Source KV is shorter than the current scale')
        object_mask = self.source_object_key_mask[0, -length:] > 0.5
        if not object_mask.any() or object_mask.all():
            return
        # Cosine per head, then average: heads have different projected spaces.
        query = F.normalize(q[0].float(), dim=-1)
        keys = F.normalize(source_k[0, :, -length:].float(), dim=-1)
        similarity = torch.matmul(query, keys.transpose(-2, -1)).mean(0)
        object_scores = similarity.masked_fill(~object_mask[None], -float('inf'))
        background_scores = similarity.masked_fill(object_mask[None], -float('inf'))
        best_object_score, best_object_index = object_scores.max(dim=-1)
        best_background_score = background_scores.max(dim=-1).values
        self.match_probe_maps[block] = {
            'source_index': best_object_index.detach().cpu(),
            'object_similarity': best_object_score.detach().float().cpu(),
            'background_similarity': best_background_score.detach().float().cpu(),
        }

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
        self._record_match_probe(module, q, source_k)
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
                strength = self._source_match_weight(q, object_k).to(out_edit.dtype)
                strength = strength * self.retain_weight
                if self.retain_query_mask is not None:
                    strength = strength * self.retain_query_mask[:, None, :, None].to(strength.dtype)
                if self.record_retain_gate:
                    active = self.query_mask.bool()[:, None, :, None]
                    active_strength = torch.where(active, strength.float(), 0.)
                    mean_gate = active_strength.sum() / (
                        active.sum() * strength.shape[1]).clamp_min(1)
                    self.retain_gate_by_layer[self.block_index[module]] = (
                        mean_gate.detach(), active_strength.amax().detach())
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


def _source_labels_at_transformer_scale(source_code, height, width, patchify):
    labels = source_code.squeeze(1).permute(0, 3, 1, 2).float()
    if patchify:
        labels = F.pixel_unshuffle(labels, 2)
    return labels.flatten(2).transpose(1, 2).long().reshape(1, height * width, -1, 1)


def _adaptive_regions(attention, disagreement, previous_confidence, previous_target,
                      given_mask, envelope, momentum, on_threshold, off_threshold,
                      clear_threshold, reliable_disagreement):
    """Return reversible target support and conservative source clearing."""
    valid = envelope > 0.5
    if not valid.any():
        return previous_confidence, previous_target, torch.zeros_like(given_mask)
    values = attention[valid]
    spread = values.amax() - values.amin()
    if spread <= 1e-6 or spread / values.mean().clamp_min(1e-6) < 0.15:
        return previous_confidence, previous_target, torch.zeros_like(given_mask)
    attention = ((attention - values.amin()) / spread).clamp(0, 1)
    evidence = (attention * (0.25 + 0.75 * disagreement)
                if reliable_disagreement else attention)
    confidence = ((1 - momentum) * previous_confidence + momentum * evidence).clamp(0, 1)
    target = torch.where(confidence >= on_threshold, 1.,
                         torch.where(confidence <= off_threshold, 0., previous_target)) * envelope
    clear = (((given_mask > 0.5) & (disagreement >= clear_threshold) & (target < 0.5)).float()
             if reliable_disagreement else torch.zeros_like(given_mask))
    return confidence, target, clear


@torch.no_grad()
def edit_image(model, vae, image: torch.Tensor, given_mask: torch.Tensor, scale_schedule,
               null_text_condition, edit_text_condition, *, retain_object=False,
               object_type='foreground', object_token_indices=(), edit_canvas=None,
               coarse_edit_canvas=None, coarse_canvas_end_scale=7,
               coarse_retain_weight=None, coarse_retain_start_scale=3,
               target_mask_scale=0.0,
               target_mask_envelope=0.75, mask_threshold=0.65,
               mask_off_threshold=0.35, mask_momentum=0.75, clear_threshold=0.8,
               mask_refine_start_scale=4,
               identity_scales=2, retain_start_scale=4, retain_start_layer=None,
               retain_weight=0.3, match_threshold=0.35,
               match_temperature=0.07, pixel_composite=False,
               composite_margin_pixels=8, pixel_feather_pixels=8,
               top_k=900, top_p=0.97, temperature=1.0, seed=None,
               saliency_block_indices=None, saliency_head_indices=None,
               diagnostic_callback=None, trajectory_callback=None,
               source_trajectory=False, per_scale_seed=False,
               write_min_coverage=0.05, reject_full_grid_write=False,
               source_bit_replay_threshold=None, source_bit_replay_start_scale=6,
               source_delta_min_log_odds=None,
               source_delta_min_target_probability=0.6,
               source_delta_start_scale=3,
               match_probe_scales=(), match_probe_blocks=(),
               match_probe_callback=None):
    """Return an edited image and sampled bit labels for one source image.

    The image must be in [-1, 1]; given_mask is the given edit anchor.
    No CFG or learned parameters are introduced. Model and VAE must be in eval mode.
    """
    if not model.t2i or not model.use_bit_label or image.shape[0] != 1 or given_mask.shape[0] != 1:
        raise ValueError('LE-VAR currently supports one text-conditioned bitwise image at a time')
    if temperature <= 0 or target_mask_scale < 0 or target_mask_envelope < target_mask_scale:
        raise ValueError('temperature must be positive and target mask envelope must cover its seed')
    if not 0 < mask_off_threshold < mask_threshold < 1 or not 0 < mask_momentum <= 1:
        raise ValueError('mask thresholds and momentum must satisfy 0 < off < on < 1 and 0 < momentum <= 1')
    if not 0 < clear_threshold <= 1 or not 0 <= retain_weight <= 1:
        raise ValueError('clear_threshold must be in (0,1] and retain_weight in [0,1]')
    if match_temperature <= 0:
        raise ValueError('match_temperature must be positive')
    if not 0 <= write_min_coverage < 1:
        raise ValueError('write_min_coverage must be in [0, 1)')
    if source_bit_replay_threshold is not None:
        if not retain_object or object_type != 'foreground':
            raise ValueError('source bit replay requires a retained foreground object')
        if not 0.5 <= source_bit_replay_threshold < 1:
            raise ValueError('source_bit_replay_threshold must be in [0.5, 1)')
        if not isinstance(source_bit_replay_start_scale, int) or not 3 <= source_bit_replay_start_scale <= len(scale_schedule):
            raise ValueError('source_bit_replay_start_scale must be within scales 3..K')
    if source_delta_min_log_odds is not None:
        if not retain_object or object_type != 'foreground':
            raise ValueError('source-delta editing requires a retained foreground object')
        if source_bit_replay_threshold is not None:
            raise ValueError('source-delta editing and source bit replay are separate ablations')
        if source_delta_min_log_odds < 0 or not 0.5 < source_delta_min_target_probability < 1:
            raise ValueError('source-delta thresholds must be nonnegative and target probability in (0.5, 1)')
        if (not isinstance(source_delta_start_scale, int)
                or not 3 <= source_delta_start_scale <= len(scale_schedule)):
            raise ValueError('source_delta_start_scale must be within scales 3..K')
    if min(composite_margin_pixels, pixel_feather_pixels) < 0:
        raise ValueError('composite margin and feather pixels must be nonnegative')
    if not isinstance(identity_scales, int) or not 1 <= identity_scales <= len(scale_schedule):
        raise ValueError('identity_scales must be between 1 and the number of scales')
    if not isinstance(coarse_canvas_end_scale, int) or not 2 <= coarse_canvas_end_scale <= len(scale_schedule):
        raise ValueError('coarse_canvas_end_scale must be a one-based scale in 2..K')
    if coarse_retain_weight is not None:
        if coarse_edit_canvas is None or not 0 <= coarse_retain_weight <= 1:
            raise ValueError('coarse_retain_weight requires a canvas and must be in [0, 1]')
        if not isinstance(coarse_retain_start_scale, int) or not 2 <= coarse_retain_start_scale <= coarse_canvas_end_scale:
            raise ValueError('coarse_retain_start_scale must be within the canvas scale interval')
    if object_type not in ('foreground', 'background', 'object'):
        raise ValueError('object_type must be foreground, background, or object')
    if object_type != 'background' and not object_token_indices:
        raise ValueError('Foreground editing requires content tokens from the target prompt')
    if not model.add_lvl_embeding_only_first_block:
        raise ValueError('LE-VAR requires add_lvl_embeding_only_first_block=1')
    if any(t != 1 for t, _, _ in scale_schedule):
        raise ValueError('LE-VAR currently supports image (T=1) scale schedules')
    if scale_schedule[0][1:] != (1, 1):
        raise ValueError('LE-VAR requires a single global token at the first scale')
    if object_type != 'background' and not 1 <= mask_refine_start_scale < len(scale_schedule):
        raise ValueError('mask_refine_start_scale must enable at least one later adaptive scale')
    if retain_object and object_type != 'background' and retain_start_scale < mask_refine_start_scale:
        raise ValueError('retain_start_scale must not precede spatial mask routing')
    if model.training or vae.training:
        raise ValueError('Set Infinity and the VAE to eval() before editing')
    given_mask = (given_mask > 0.5).float()
    if edit_canvas is not None:
        if edit_canvas.shape != given_mask.shape:
            raise ValueError('edit_canvas must have the same shape as given_mask')
        if object_type == 'background':
            raise ValueError('edit_canvas is only used for foreground or object edits')
        edit_canvas = (edit_canvas > 0.5).float()
    if coarse_edit_canvas is not None:
        if object_type != 'foreground' or not retain_object:
            raise ValueError('coarse_edit_canvas is only for retained foreground edits')
        if coarse_edit_canvas.shape != given_mask.shape:
            raise ValueError('coarse_edit_canvas must have the same shape as given_mask')
        coarse_edit_canvas = (coarse_edit_canvas > 0.5).float()
        if ((given_mask > 0.5) & (coarse_edit_canvas < 0.5)).any():
            raise ValueError('coarse_edit_canvas must contain the given mask')
    source_edit_mask = 1 - given_mask if object_type == 'background' else given_mask
    # The envelope bounds target-mask expansion. The VAE decoder may still alter
    # exterior pixels unless optional pixel compositing is enabled.
    target_seed = (source_edit_mask if object_type == 'background'
                   else expand_mask(given_mask, target_mask_scale))
    target_envelope = (source_edit_mask if object_type == 'background'
                       else expand_mask(given_mask, target_mask_envelope))
    if edit_canvas is not None:
        target_envelope = torch.maximum(target_envelope, edit_canvas)
    if coarse_edit_canvas is not None:
        target_envelope = torch.maximum(target_envelope, coarse_edit_canvas)
    target_mask = target_seed
    mask_confidence = target_seed * mask_threshold
    clear_mask = torch.zeros_like(target_seed)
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
    source_anchor_history = []
    preserve_key_history = []
    output_bits = []
    ever_write_region = torch.zeros_like(source_edit_mask)
    rng = torch.Generator(device=image.device)
    if seed is not None:
        rng.manual_seed(seed)
    controller = LEVARController(
        model, null_kv, edit_kv, retain_object, object_token_indices,
        retain_start_scale, retain_start_layer, retain_weight,
        match_threshold, match_temperature,
        saliency_block_indices=saliency_block_indices,
        saliency_head_indices=saliency_head_indices,
    )
    controller.record_retain_gate = diagnostic_callback is not None
    if match_probe_callback is not None:
        controller.match_probe_scales = frozenset(match_probe_scales)
        controller.match_probe_blocks = frozenset(match_probe_blocks)
        if any(not 1 <= scale <= len(scale_schedule) for scale in match_probe_scales):
            raise ValueError('Match probe scale is outside the schedule')
        if any(not 0 <= block < len(controller.blocks) for block in match_probe_blocks):
            raise ValueError('Match probe block is outside the model depth')
    try:
        for scale_index, (_, height, width) in enumerate(scale_schedule):
            saliency = None
            block_attention = None
            disagreement = None
            reliable_disagreement = False
            disagreement_p95 = None
            selected_token_positions = ()
            target_probe_logits = null_probe_logits = None
            # A clear proposal is valid only at the scale where it was measured.
            clear_mask = torch.zeros_like(clear_mask)
            source_code = source_bits[scale_index]
            if source_code.shape[0] != 1 or source_code.ndim != 5:
                raise ValueError('Expected source bit codes shaped [1, 1, H, W, D]')
            controller.source_step()
            source_hidden = model.add_lvl_embeding(source_stage.clone(), scale_index, scale_schedule)
            for block in model.unregistered_blocks:
                source_hidden = block(source_hidden, null_ada, null_kv, None, scale_schedule=scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=scale_index)
            controller.finish_source()

            # Probe the *current* scale before its routed edit pass. Standard SA in
            # probe mode uses edited history; finish_probe restores that history.
            probe_for_mask = object_type != 'background' and scale_index >= mask_refine_start_scale
            probe_for_delta = (source_delta_min_log_odds is not None
                               and scale_index + 1 >= source_delta_start_scale)
            if probe_for_mask or probe_for_delta:
                anchor = mask_at_scale(source_edit_mask, height, width)
                envelope_at_scale = mask_at_scale(target_envelope, height, width)
                collect_block_maps = (probe_for_mask and diagnostic_callback is not None
                                      and scale_index == len(scale_schedule) - 1)
                controller.probe_step(anchor, envelope_at_scale, edit_kv, probe_for_mask,
                                      collect_block_maps=collect_block_maps)
                try:
                    probe_hidden = model.add_lvl_embeding(edited_stage.clone(), scale_index, scale_schedule)
                    for block in model.unregistered_blocks:
                        probe_hidden = block(probe_hidden, edit_ada, edit_kv, None,
                                             scale_schedule=scale_schedule,
                                             rope2d_freqs_grid=model.rope2d_freqs_grid,
                                             scale_ind=scale_index)
                    saliency = controller.target_saliency(height, width) if probe_for_mask else None
                    if probe_for_mask and controller.selected_token_indices is not None:
                        valid_token_positions = [i for i in object_token_indices
                                                 if i < edit_kv[0].shape[0]]
                        selected_token_positions = tuple(
                            int(valid_token_positions[int(i)])
                            for i in controller.selected_token_indices.tolist()
                        )
                    if collect_block_maps:
                        block_attention = controller.block_attention_maps(height, width)
                finally:
                    controller.finish_probe()
                if saliency is not None or probe_for_delta:
                    controller.probe_step(anchor, envelope_at_scale, null_kv, False)
                    try:
                        null_hidden = model.add_lvl_embeding(edited_stage.clone(), scale_index, scale_schedule)
                        for block in model.unregistered_blocks:
                            null_hidden = block(null_hidden, null_ada, null_kv, None,
                                                scale_schedule=scale_schedule,
                                                rope2d_freqs_grid=model.rope2d_freqs_grid,
                                                scale_ind=scale_index)
                    finally:
                        controller.finish_probe()
                    null_probe_logits = model.get_logits(
                        null_hidden, null_cond.float().unsqueeze(1)).float().reshape(1, height * width, -1, 2)
                    target_probe_logits = model.get_logits(
                        probe_hidden, edit_cond.float().unsqueeze(1)).float().reshape(1, height * width, -1, 2)
                    if saliency is not None:
                        labels = _source_labels_at_transformer_scale(
                            source_code, height, width, model.apply_spatial_patchify)
                        null_prob = null_probe_logits.softmax(-1)
                        target_prob = target_probe_logits.softmax(-1)
                        disagreement = (null_prob.gather(-1, labels) -
                                        target_prob.gather(-1, labels)).clamp_min(0).mean(-2)
                        disagreement = disagreement.reshape(1, 1, height, width)
                        disagreement = F.interpolate(disagreement, size=target_mask.shape[-2:],
                                                     mode='bilinear', align_corners=False)
                        reference = disagreement[target_envelope > 0.5]
                        scale = torch.quantile(reference, 0.95) if reference.numel() else disagreement.new_tensor(0.)
                        disagreement_p95 = float(scale.item())
                        reliable_disagreement = bool(scale > 0.05)
                        if reliable_disagreement:
                            disagreement = (disagreement / scale).clamp(0, 1)
                        else:
                            disagreement = torch.zeros_like(disagreement)
                        saliency = F.interpolate(saliency, size=target_mask.shape[-2:],
                                                 mode='bilinear', align_corners=False)
                        mask_confidence, target_mask, clear_mask = _adaptive_regions(
                            saliency, disagreement, mask_confidence, target_mask,
                            source_edit_mask, target_envelope, mask_momentum,
                            mask_threshold, mask_off_threshold, clear_threshold,
                            reliable_disagreement)

            early_global = object_type != 'background' and scale_index < mask_refine_start_scale
            coarse_canvas_active = (coarse_edit_canvas is not None
                                    and identity_scales <= scale_index < coarse_canvas_end_scale)
            if early_global:
                target_queries = torch.ones(1, height * width, device=image.device)
            elif coarse_canvas_active:
                target_queries = mask_at_scale(coarse_edit_canvas, height, width,
                                               min_coverage=write_min_coverage)
            else:
                target_queries = mask_at_scale(target_mask, height, width,
                                               fully_inside=object_type == 'background',
                                               min_coverage=write_min_coverage)
            if coarse_canvas_active:
                write_region = coarse_edit_canvas
            elif early_global or object_type == 'background':
                write_region = torch.maximum(source_edit_mask, target_mask)
            else:
                write_region = torch.maximum(target_mask, clear_mask)
            ever_write_region = torch.maximum(ever_write_region, write_region)
            write_mask = mask_at_scale(write_region, height, width,
                                       fully_inside=object_type == 'background',
                                       min_coverage=write_min_coverage)
            source_anchor_at_scale = mask_at_scale(given_mask, height, width)
            write_mask_history.append(write_mask)
            source_anchor_history.append(source_anchor_at_scale)
            preserve_key_history.append(1 - write_mask)
            key_mask = torch.cat(write_mask_history, dim=1)
            source_object_key_mask = torch.cat(source_anchor_history, dim=1)
            source_preserve_key_mask = torch.cat(preserve_key_history, dim=1)

            keep_source_scale = scale_index == 0 or (retain_object and scale_index < identity_scales)
            if reject_full_grid_write and not keep_source_scale and bool(write_mask.bool().all()):
                raise RuntimeError(
                    f'Full-grid write at scale {scale_index + 1} ({height}x{width}); '
                    'reduce the canvas or raise write_min_coverage'
                )
            # The ablation adds weak source KV only before the ordinary retain
            # schedule begins, so canvas and staged runs match from that point on.
            weak_retain = (coarse_canvas_active and coarse_retain_weight is not None
                           and coarse_retain_start_scale <= scale_index + 1
                           and scale_index < retain_start_scale)
            retain_anchor = (mask_at_scale(given_mask, height, width,
                                          min_coverage=write_min_coverage)
                             if weak_retain else None)
            controller.edit_step(target_queries, key_mask, source_object_key_mask,
                                 source_preserve_key_mask, scale_index,
                                 retain_weight_override=(coarse_retain_weight if weak_retain else None),
                                 retain_query_mask=retain_anchor)
            controller.collect_saliency = False
            edited_hidden = model.add_lvl_embeding(edited_stage.clone(), scale_index, scale_schedule)
            spatial_ada = null_ada.lerp(edit_ada, target_queries[:, :, None, None].to(null_ada.dtype))
            for block in model.unregistered_blocks:
                edited_hidden = block(edited_hidden, spatial_ada, edit_kv, None, scale_schedule=scale_schedule,
                                      rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=scale_index)
            controller.finish_edit()

            if match_probe_callback is not None and controller.match_probe_maps:
                match_probe_callback(
                    scale_index=scale_index, height=height, width=width,
                    matches=controller.match_probe_maps,
                    source_object_mask=source_anchor_at_scale,
                    target_change_mask=target_mask,
                    attention=saliency,
                    write_region=write_region,
                    candidate_envelope=(coarse_edit_canvas if coarse_edit_canvas is not None
                                        else target_envelope),
                )

            # A retained source scale must also have an identical KV prefix.
            if keep_source_scale:
                controller.edited_cache = controller.source_cache.copy()

            target_shape = vae_schedule[-1]
            source_codes = vae.quantizer.lfq.indices_to_codes(source_code, label_type='bit_label')
            source_up = F.interpolate(source_codes, size=target_shape, mode=vae.quantizer.z_interplote_up)
            actual_write_region = (torch.zeros_like(write_region)
                                   if diagnostic_callback is not None else None)
            replay_fraction = 0.0
            replay_coverage = 0.0
            replay_map = None
            delta_flip_fraction = 0.0
            delta_flip_map = None
            if keep_source_scale:
                sampled = source_code
                edited_up = source_up
                output_code = source_code
            else:
                if probe_for_delta:
                    if target_probe_logits is None or null_probe_logits is None:
                        raise RuntimeError('Source-delta editing requires shared-context text probes')
                    source_labels = _source_labels_at_transformer_scale(
                        source_code, height, width, model.apply_spatial_patchify
                    ).squeeze(-1)
                    if source_labels.shape != target_probe_logits.shape[:-1]:
                        raise ValueError('Source bit labels and text probes are misaligned')
                    # Shared edited prefix: text-induced log-odds movement away
                    # from a source bit is the only reason to flip that bit.
                    log_odds_shift = ((target_probe_logits[..., 1] - target_probe_logits[..., 0])
                                      - (null_probe_logits[..., 1] - null_probe_logits[..., 0]))
                    toward_opposite = log_odds_shift * (1 - 2 * source_labels)
                    opposite_probability = target_probe_logits.softmax(-1).gather(
                        -1, (1 - source_labels).unsqueeze(-1)).squeeze(-1)
                    flip_bits = (write_mask.bool().unsqueeze(-1)
                                 & (toward_opposite >= source_delta_min_log_odds)
                                 & (opposite_probability >= source_delta_min_target_probability))
                    sampled = torch.bitwise_xor(source_labels, flip_bits.long())
                    delta_flip_fraction = float(flip_bits.float().mean().item())
                    if diagnostic_callback is not None:
                        delta_flip_map = flip_bits.float().mean(-1).reshape(1, 1, height, width)
                else:
                    spatial_cond = null_cond.float().unsqueeze(1).lerp(
                        edit_cond.float().unsqueeze(1), target_queries.unsqueeze(-1).float()
                    )
                    logits = model.get_logits(edited_hidden, spatial_cond).div(temperature).reshape(1, height * width, -1, 2)
                    if per_scale_seed and seed is not None:
                        rng.manual_seed(seed + 104729 * scale_index)
                    replay_bits = None
                    if (source_bit_replay_threshold is not None
                            and scale_index + 1 >= source_bit_replay_start_scale):
                        # Preserve source appearance only when the target-conditioned
                        # model already considers that exact bit plausible.
                        source_labels = _source_labels_at_transformer_scale(
                            source_code, height, width, model.apply_spatial_patchify
                        ).squeeze(-1)
                        if source_labels.shape != logits.shape[:-1]:
                            raise ValueError('Source bit labels and target bit logits are misaligned')
                        eligible = (mask_at_scale(given_mask, height, width,
                                                  min_coverage=write_min_coverage).bool()
                                    & write_mask.bool() & target_queries.bool())
                        if bool(eligible.any()):
                            source_probability = logits.float().softmax(-1).gather(
                                -1, source_labels.unsqueeze(-1)).squeeze(-1)
                            replay_bits = eligible.unsqueeze(-1) & (
                                source_probability >= source_bit_replay_threshold)
                            replay_fraction = float(
                                replay_bits.sum().item() / (eligible.sum().item() * source_labels.shape[-1]))
                            replay_coverage = float(replay_bits.float().mean().item())
                            if diagnostic_callback is not None:
                                replay_map = replay_bits.float().mean(-1).reshape(1, 1, height, width)
                    sampled = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                        logits.reshape(1, -1, 2), top_k=min(top_k, 2), top_p=top_p, rng=rng, num_samples=1
                    )[:, :, 0].reshape(1, height * width, -1)
                    if replay_bits is not None:
                        sampled = torch.where(replay_bits, source_labels, sampled)
                sampled = sampled.reshape(1, height, width, -1)
                if model.apply_spatial_patchify:
                    sampled = F.pixel_shuffle(sampled.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
                sampled = sampled.unsqueeze(1)
                if sampled.shape != source_code.shape:
                    raise ValueError(f'Sampled bits {sampled.shape} do not match source bits {source_code.shape}')
                code_height, code_width = source_code.shape[2:4]
                code_mask = mask_at_scale(write_region, code_height, code_width,
                                          fully_inside=object_type == 'background',
                                          min_coverage=write_min_coverage)
                if reject_full_grid_write and bool(code_mask.bool().all()):
                    raise RuntimeError(
                        f'Full code-grid write at scale {scale_index + 1} '
                        f'({code_height}x{code_width}); reduce the canvas or '
                        'raise write_min_coverage'
                    )
                if diagnostic_callback is not None:
                    actual_write_region = F.interpolate(
                        code_mask.reshape(1, 1, code_height, code_width),
                        size=write_region.shape[-2:], mode='nearest',
                    )
                merged = torch.where(code_mask.reshape(1, 1, code_height, code_width, 1).bool(),
                                     sampled, source_code)
                merged_codes = vae.quantizer.lfq.indices_to_codes(merged, label_type='bit_label')
                edited_up = F.interpolate(merged_codes, size=target_shape,
                                          mode=vae.quantizer.z_interplote_up)
                output_code = merged
            output_bits.append(output_code)
            if diagnostic_callback is not None:
                gate_values = list(controller.retain_gate_by_layer.values())
                diagnostic_callback(
                    scale_index=scale_index, attention=saliency, disagreement=disagreement,
                    disagreement_reliable=reliable_disagreement,
                    confidence=mask_confidence, target=target_mask,
                    clear=clear_mask, write_region=write_region,
                    actual_write_region=actual_write_region,
                    block_attention=block_attention,
                    disagreement_p95=disagreement_p95,
                    selected_token_positions=selected_token_positions,
                    coarse_canvas_active=coarse_canvas_active,
                    source_object_weight=controller.retain_weight,
                    source_retain_gate_mean=(float(torch.stack([value[0] for value in gate_values]).mean().item())
                                             if gate_values else 0.0),
                    source_retain_gate_max=(float(torch.stack([value[1] for value in gate_values]).amax().item())
                                            if gate_values else 0.0),
                    source_bit_replay_fraction=replay_fraction,
                    source_bit_replay_coverage=replay_coverage,
                    source_bit_replay_map=replay_map,
                    source_delta_flip_fraction=delta_flip_fraction,
                    source_delta_flip_map=delta_flip_map,
                )
            source_sum = source_up if source_sum is None else source_sum + source_up
            edited_sum = edited_up if edited_sum is None else edited_sum + edited_up
            if trajectory_callback is not None:
                stage_image = vae.decode(edited_sum.squeeze(-3)).float()
                source_stage_image = (vae.decode(source_sum.squeeze(-3)).float()
                                      if source_trajectory else None)
                trajectory_callback(scale_index=scale_index, edited_image=stage_image,
                                    source_image=source_stage_image)
            if scale_index + 1 < len(scale_schedule):
                next_shape = vae_schedule[scale_index + 1]
                source_stage = _next_stage(model, vae, source_sum, next_shape, model.apply_spatial_patchify)
                edited_stage = _next_stage(model, vae, edited_sum, next_shape, model.apply_spatial_patchify)
        result = (stage_image if trajectory_callback is not None
                  else vae.decode(edited_sum.squeeze(-3)).float())
        if pixel_composite:
            # Optional exact exterior preservation; can introduce visible seams.
            final_write_region = ever_write_region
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
