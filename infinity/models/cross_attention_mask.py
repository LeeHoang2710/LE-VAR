"""Training-free MLN-style attention-difference masks for Infinity-2B.

Both prompt passes replay exactly the same VAE bit labels from the source image.
Only the text condition changes. This module observes cross attention; it does
not alter model outputs, sample edited bits, or use the IMBA source mask.
"""

from __future__ import annotations

from contextlib import contextmanager
from difflib import SequenceMatcher
from itertools import zip_longest

import torch
import torch.nn.functional as F

from infinity.models.basic import CrossAttnBlock
from infinity.models.levar import _next_stage, _project_text
from infinity.models.t5_word_alignment import content_word_spans, aligned_word_pairs


# The released Switti code filters these CLIP whole-word tokens before its
# position-wise comparison. Infinity uses T5, so we apply the same word list
# to T5 pieces that start a word; this is a tokenizer adaptation, not parity.
SWITTI_STOPWORDS = {
    'a', 'with', 'cup', 'of', 'on', 'photo', 'cat', 'standing',
    'rocks', 'near', 'the', 'ocean', ',',
}


def source_word_positions(source_tokens):
    """Source T5 positions retained for the Switti-style comparison."""
    positions = []
    for i, token in enumerate(source_tokens):
        word = token.lstrip('▁').lower()
        if not (token.startswith('▁') or token == ',') or word not in SWITTI_STOPWORDS:
            positions.append(i)
    if not positions:
        raise ValueError('No source T5 tokens remain after stopword filtering')
    return positions


def switti_position_difference(source_maps, target_maps, source_tokens, quantile=0.80,
                               normalize=True):
    """Switti's source-position, zero-padded absolute attention difference.

    The maps must contain only non-special T5 tokens. Positions are selected
    once from the source prompt and reused for the target prompt. The final
    max-normalized mean and quantile match MLN.edit_mask's arithmetic.
    """
    if not 0 < quantile < 1:
        raise ValueError('quantile must lie in (0, 1)')
    if source_maps.shape[0] != len(source_tokens) or source_maps.shape[1:] != target_maps.shape[1:]:
        raise ValueError('Attention maps and source tokens are inconsistent')
    selected = source_word_positions(source_tokens)
    zero = torch.zeros_like(source_maps[0])
    src = torch.stack([source_maps[i] for i in selected])
    tgt = torch.stack([target_maps[i] if i < len(target_maps) else zero for i in selected])
    per_token = (src - tgt).abs()
    peak = per_token.max()
    if peak <= 0:
        delta = torch.zeros_like(src[0])
    elif normalize:
        # MLN first divides by the global maximum, then averages, then
        # divides by the averaged map's maximum.
        delta = (per_token / peak).mean(dim=0)
        delta = delta / delta.max().clamp(min=1e-12)
    else:
        delta = per_token.mean(dim=0)
    mask = (delta > torch.quantile(delta.flatten(), quantile)).float()
    return delta, mask, selected, src, tgt


def t5_word_difference(source_maps, target_maps, source_tokens, target_tokens,
                       quantile=0.80, normalize=True):
    """Compare corresponding content words after joining T5 subword pieces.

    This is an Infinity-specific correction for T5 tokenization. It drops
    standalone whitespace-marker tokens, then pairs words by sequence rather
    than raw token position. It retains Switti's absolute-difference,
    mean-over-words, max-normalize, and quantile-mask arithmetic.
    """
    if not 0 < quantile < 1:
        raise ValueError('quantile must lie in (0, 1)')
    if (source_maps.shape[0] != len(source_tokens) or
            target_maps.shape[0] != len(target_tokens) or
            source_maps.shape[1:] != target_maps.shape[1:]):
        raise ValueError('Attention maps and T5 tokens are inconsistent')
    source_spans = content_word_spans(source_tokens)
    target_spans = content_word_spans(target_tokens)
    if not source_spans or not target_spans:
        raise ValueError('No content words remain after T5 word grouping')
    source_words = [word for word, _ in source_spans]
    target_words = [word for word, _ in target_spans]
    pairs, changed = aligned_word_pairs(source_words, target_words)
    if not changed:
        raise ValueError('Source and target content words are identical')
    src_word_maps = [source_maps[list(indices)].sum(0) for _, indices in source_spans]
    tgt_word_maps = [target_maps[list(indices)].sum(0) for _, indices in target_spans]
    zero = torch.zeros_like(src_word_maps[0])
    src = torch.stack([src_word_maps[i] if i is not None else zero for i, _ in pairs])
    tgt = torch.stack([tgt_word_maps[j] if j is not None else zero for _, j in pairs])
    per_word = (src - tgt).abs()
    peak = per_word.max()
    if peak <= 0:
        delta = torch.zeros_like(zero)
    elif normalize:
        delta = (per_word / peak).mean(0)
        delta = delta / delta.max().clamp(min=1e-12)
    else:
        delta = per_word.mean(0)
    mask = (delta > torch.quantile(delta.flatten(), quantile)).float()
    source_labels = [source_words[i] if i is not None else '∅' for i, _ in pairs]
    target_labels = [target_words[j] if j is not None else '∅' for _, j in pairs]
    return delta, mask, src, tgt, source_labels, target_labels, changed


def aligned_token_pairs(source_ids, target_ids):
    """Pair common T5 tokens, then pair substitutions in their local order."""
    pairs, changed = [], []
    for tag, s0, s1, t0, t1 in SequenceMatcher(
        a=source_ids, b=target_ids, autojunk=False
    ).get_opcodes():
        if tag == 'equal':
            pairs.extend((i, j) for i, j in zip(range(s0, s1), range(t0, t1)))
            continue
        for i, j in zip_longest(range(s0, s1), range(t0, t1)):
            pairs.append((i, j))
            changed.append((i, j))
    return pairs, changed


class AttentionCollector:
    """Read head-averaged attention to each text token at one VAR scale."""

    def __init__(self, model, layers, height, width, query_chunk=256, keep_heads=False):
        self.blocks = [b for b in model.unregistered_blocks if isinstance(b, CrossAttnBlock)]
        if len(self.blocks) != len(model.unregistered_blocks):
            raise ValueError('Expected one CrossAttnBlock per Infinity layer')
        self.layers = tuple(layers)
        if not self.layers or min(self.layers) < 0 or max(self.layers) >= len(self.blocks):
            raise ValueError('Selected layer range is outside the Infinity transformer')
        self.height, self.width = height, width
        self.query_chunk = query_chunk
        self.keep_heads = keep_heads
        self.sum = None
        self.count = 0
        self.layer_maps = {}
        self.head_maps = {}

    def _observe(self, layer_index, module, args):
        query, ca_kv = args
        compact, offsets, _ = ca_kv
        if query.shape[0] != 1 or query.shape[1] != self.height * self.width:
            raise ValueError('Cross attention query grid does not match selected scale')
        if len(offsets) != 2 or int(offsets[0]) != 0 or int(offsets[1]) != compact.shape[0]:
            raise ValueError('This probe expects one unpadded text condition')
        heads, width = module.num_heads, module.head_dim
        q = module.mat_q(query).reshape(1, -1, heads, width)[0].permute(1, 0, 2)
        k_weight = module.mat_kv.weight[:module.embed_dim]
        k = F.linear(compact, k_weight).reshape(-1, heads, width).permute(1, 2, 0)
        per_token = []
        for part in q.split(self.query_chunk, dim=1):
            scores = (part.float() @ k.float()) * module.scale
            probabilities = scores.softmax(dim=-1)
            per_token.append((probabilities.permute(0, 2, 1) if self.keep_heads else
                              probabilities.mean(dim=0).transpose(0, 1)).cpu())
        if self.keep_heads:
            head_maps = torch.cat(per_token, dim=2).reshape(
                heads, compact.shape[0], self.height, self.width)
            self.head_maps[layer_index] = head_maps
            maps = head_maps.mean(dim=0)
        else:
            maps = torch.cat(per_token, dim=1).reshape(compact.shape[0], self.height, self.width)
        self.sum = maps if self.sum is None else self.sum + maps
        self.layer_maps[layer_index] = maps
        self.count += 1

    @contextmanager
    def hooks(self):
        handles = [self.blocks[i].ca.register_forward_pre_hook(
            lambda module, args, layer=i: self._observe(layer, module, args)
        ) for i in self.layers]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def result(self):
        if self.count != len(self.layers):
            raise RuntimeError(f'Collected {self.count} layers; expected {len(self.layers)}')
        return self.sum / self.count

    def per_layer(self):
        if self.count != len(self.layers) or set(self.layer_maps) != set(self.layers):
            raise RuntimeError('Per-layer attention capture is incomplete')
        return torch.stack([self.layer_maps[i] for i in self.layers])

    def per_layer_heads(self):
        if not self.keep_heads or set(self.head_maps) != set(self.layers):
            raise RuntimeError('Per-head attention capture is incomplete')
        return torch.stack([self.head_maps[i] for i in self.layers])


@torch.inference_mode()
def source_conditioned_attention(model, vae, source_bits, text_condition,
                                 scale_schedule, layers, query_chunk=256,
                                 return_layers=False, return_heads=False):
    """Teacher-force all source scales; return text-token maps on the last grid."""
    if model.training or vae.training:
        raise ValueError('Model and VAE must be in eval mode')
    if model.apply_spatial_patchify:
        raise ValueError('This probe has only been checked for non-patchified Infinity-2B')
    if len(source_bits) != len(scale_schedule):
        raise ValueError('Source bit count and scale schedule differ')
    vae_schedule = [(t, h, w) for t, h, w in scale_schedule]
    pooled, ca_kv = _project_text(model, text_condition)
    with torch.amp.autocast('cuda', enabled=False):
        ada = model.shared_ada_lin(pooled.float()).float().contiguous()
    stage = pooled.unsqueeze(1) + model.pos_start
    summed = None
    _, height, width = scale_schedule[-1]
    if return_heads and not return_layers:
        raise ValueError('Per-head capture also requires per-layer capture')
    collector = AttentionCollector(model, layers, height, width, query_chunk,
                                   keep_heads=return_heads)
    for block in model.unregistered_blocks:
        block.sa.kv_caching(True)
    try:
        for si, source_code in enumerate(source_bits):
            hidden = model.add_lvl_embeding(stage.clone(), si, scale_schedule)
            with collector.hooks() if si == len(scale_schedule) - 1 else _nullcontext():
                for block in model.unregistered_blocks:
                    hidden = block(hidden, ada, ca_kv, None, scale_schedule=scale_schedule,
                                   rope2d_freqs_grid=model.rope2d_freqs_grid, scale_ind=si)
            if si + 1 < len(scale_schedule):
                codes = vae.quantizer.lfq.indices_to_codes(source_code, label_type='bit_label')
                up = F.interpolate(codes, size=vae_schedule[-1], mode=vae.quantizer.z_interplote_up)
                summed = up if summed is None else summed + up
                stage = _next_stage(model, vae, summed, vae_schedule[si + 1], False)
    finally:
        for block in model.unregistered_blocks:
            block.sa.kv_caching(False)
    if return_heads:
        return collector.per_layer(), collector.per_layer_heads()
    return collector.per_layer() if return_layers else collector.result()


@contextmanager
def _nullcontext():
    yield


def difference_map(source_maps, target_maps, source_ids, target_ids, *, changed_only=False):
    """Unnormalized per-token absolute difference for one layer or layer average.

    Shared tokens align by T5 ID. Local substitutions align in order; insertions
    and deletions compare against zero. This avoids shifting every later token
    when the two captions have different token counts.
    """
    if source_maps.shape[0] != len(source_ids) or target_maps.shape[0] != len(target_ids):
        raise ValueError('Attention map count must equal non-special token count')
    if source_maps.shape[1:] != target_maps.shape[1:]:
        raise ValueError('Attention grids differ')
    pairs, changed = aligned_token_pairs(source_ids, target_ids)
    if not changed:
        raise ValueError('Source and target prompts tokenize identically')
    if changed_only:
        pairs = changed
    zero = torch.zeros_like(source_maps[0])
    differences = [((source_maps[i] if i is not None else zero) -
                    (target_maps[j] if j is not None else zero)).abs() for i, j in pairs]
    return torch.stack(differences).mean(dim=0), changed


def difference_mask(source_maps, target_maps, source_ids, target_ids, quantile=0.80):
    """MLN-style absolute per-token map difference, normalized and thresholded."""
    if not 0 < quantile < 1:
        raise ValueError('quantile must lie in (0, 1)')
    delta, changed = difference_map(source_maps, target_maps, source_ids, target_ids)
    peak = delta.max()
    if peak <= 0:
        return delta, torch.zeros_like(delta), changed
    delta = delta / peak
    mask = (delta > torch.quantile(delta.flatten(), quantile)).float()
    return delta, mask, changed
