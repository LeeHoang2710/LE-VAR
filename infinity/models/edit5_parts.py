"""
edit5: where does Infinity's cross-attention put the parts of the object ("head", "body", "legs")? (docs/EDIT5_PARTS.md)

The part words are never given to the model. They form a separate probe text; at each block the image tokens of the
edit row and of the source row are compared with the K of that text. The generated image does not change.
"""
from typing import Dict, List, Sequence, Tuple

import torch

from infinity.models.cpam_editor import ca_probs, token_maps
from infinity.models.edit3_baseline import ROW_E, ROW_S
from infinity.models.edit3_refine import object_heat

ROWS = dict(edit=ROW_E, source=ROW_S)


def word_token_ids(tokenizer, text: str, word: str) -> List[int]:
    """Positions of word's tokens in tokenizer(text) (first occurrence)."""
    seq = list(tokenizer(text, add_special_tokens=True).input_ids)
    sub = list(tokenizer(word, add_special_tokens=False).input_ids)
    for i in range(len(seq) - len(sub) + 1):
        if sub and seq[i:i + len(sub)] == sub:
            return list(range(i, i + len(sub)))
    raise ValueError(f'{word!r} not found in the tokens of {text!r}')


class PartProbe:
    """ca_probe hook of baseline_edit: per row, block band, word and scale, the word's cross-attention map
    (each head and token min-max normalised over positions, then averaged: token_maps)."""

    def __init__(self, kv: torch.Tensor, words: Dict[str, List[int]], bands: Sequence[Tuple[int, int]],
                 scales: Tuple[int, int]):
        """kv: projected K/V of the probe text [N, D]; bands: inclusive block bands; scales: 0-based inclusive."""
        self.kv, self.words, self.bands, self.scales = kv, words, list(bands), scales
        self.sum: Dict[tuple, torch.Tensor] = {}

    @torch.no_grad()
    def __call__(self, si: int, layer_idx: int, blk, x_ca: torch.Tensor):
        if not self.scales[0] <= si <= self.scales[1]:
            return
        bands = [b for b, (lo, hi) in enumerate(self.bands) if lo <= layer_idx <= hi]
        if not bands:
            return
        for name, row in ROWS.items():
            attn = ca_probs(blk, x_ca[row:row + 1], self.kv)                                   # [H, L, N]
            for word, ids in self.words.items():
                m = token_maps(attn, ids).mean(0)                                               # [L]
                for b in bands:
                    key = (name, b, word, si)
                    self.sum[key] = self.sum[key] + m if key in self.sum else m

    def maps(self, row: str, band: int, schedule, grid: Tuple[int, int]) -> torch.Tensor:
        """[words, gh, gw] in 0..1: mean over the probed scales, each min-max normalised."""
        out = []
        for word in self.words:
            per_scale = [self.sum[(row, band, word, si)].view(*schedule[si][1:])
                         for si in range(self.scales[0], self.scales[1] + 1)]
            out.append(object_heat(per_scale, grid, (0, len(per_scale) - 1)))
        return torch.stack(out)


def part_labels(maps: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """[n] winning word of each object cell, after standardising every word's map over the object."""
    v = maps.flatten(1)[:, cells].float()
    return ((v - v.mean(1, keepdim=True)) / v.std(1, keepdim=True).clamp_min(1e-6)).argmax(0)


def part_centres(maps: torch.Tensor, cells: torch.Tensor, pos: torch.Tensor, top: float = 0.15) -> torch.Tensor:
    """[words, 2] (y, x): mean position of the top fraction of the object cells, per word. pos: [gh*gw, 2]."""
    k = max(1, round(top * len(cells)))
    return pos[cells][maps.flatten(1)[:, cells].topk(k, dim=1).indices].mean(1)


def map_overlap(maps: torch.Tensor, cells: torch.Tensor) -> float:
    """Mean correlation between the words' maps over the object: near 1 = the words say the same thing."""
    c = torch.corrcoef(maps.flatten(1)[:, cells].float())
    n = len(c)
    return float((c.sum() - c.diagonal().sum()) / (n * (n - 1)))


def move_points(p: torch.Tensor, old: Sequence[float], new: Sequence[float]) -> torch.Tensor:
    """Points (y, x) under the affine map of box old -> box new (y0, x0, y1, x1), as SRC_POS=box does."""
    a, b = (torch.tensor(v, device=p.device, dtype=p.dtype) for v in (old, new))
    return (p - a[:2]) / (a[2:] - a[:2]).clamp_min(1e-6) * (b[2:] - b[:2]) + b[:2]
