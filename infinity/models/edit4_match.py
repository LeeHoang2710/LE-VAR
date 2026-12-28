"""
edit4, step 1-2: match the parts of the source object to the new pose with Infinity's own likelihood
(docs/EDIT4_MATCH.md). No extra network and no training.

The pose pass (edit3_baseline.baseline_edit without retain, record_scales=...) gives, at each recorded scale k,
the target prompt's log-odds z_i of every bit of token i and the running sum E before that scale. For a token i of the
new object and a token j of the source object:

    b_ij = [ down_k(F_src)_j - down_k(E)_i > 0 ]      the bits that would turn the edit at i into the source at j
    s_ij = mean over bits of log p_i(b_ij)            how plausible the target prompt finds them there

s is computed on one common token grid for every scale, standardised per scale and averaged. A balanced transport plan
(Sinkhorn) then spreads the matches over the whole source object: with a plain nearest match many tokens may pick the
same generic patch.

Coordinates are (y, x) token centres in image fractions. Cells are flat indices on the common grid.
"""
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- grids

def centres(h: int, w: int, device=None) -> torch.Tensor:
    """[h*w, 2] token centres (y, x) in image fractions."""
    y = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    x = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    return torch.stack((y[:, None].expand(h, w).flatten(), x[None].expand(h, w).flatten()), -1)


def cell_index(pos: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Flat index on an h x w grid of the cell that contains each position [n, 2]."""
    y = (pos[:, 0] * h).long().clamp(0, h - 1)
    x = (pos[:, 1] * w).long().clamp(0, w - 1)
    return y * w + x


def scale_tokens(latent: torch.Tensor, hw: Tuple[int, int], patchify: bool) -> torch.Tensor:
    """Latent on the finest VAE grid [1, d, 1, H, W] -> tokens [h*w, d'] of an (h, w) token grid, downsampled like the
    residual quantiser does ('area'), with the bit layout of the sampled labels."""
    h, w = hw
    size = (1, 2 * h, 2 * w) if patchify else (1, h, w)
    x = latent.float()
    if tuple(x.shape[-3:]) != size:
        x = F.interpolate(x, size=size, mode='area')
    x = x.squeeze(2)
    if patchify:
        x = F.pixel_unshuffle(x, 2)
    return x[0].flatten(1).transpose(0, 1)


def source_latent(vae, src_bits: List[torch.Tensor], vae_schedule: Sequence[Tuple[int, int, int]]) -> torch.Tensor:
    """Sum of the source residuals of every scale on the finest VAE grid [1, d, 1, H, W]."""
    total = 0.0
    for bits, (_, h, w) in zip(src_bits, vae_schedule):
        codes = vae.quantizer.lfq.indices_to_codes(bits.reshape(1, 1, h, w, -1).long(), label_type='bit_label').float()
        if (1, h, w) != tuple(vae_schedule[-1]):
            codes = F.interpolate(codes, size=tuple(vae_schedule[-1]), mode=vae.quantizer.z_interplote_up)
        total = total + codes
    return total


# ---------------------------------------------------------------------------------------------- scores

def pair_scores(z: torch.Tensor, edit: torch.Tensor, src: torch.Tensor, chunk: int = 128) -> torch.Tensor:
    """s [n, m]: mean log-likelihood per bit of source token j at edit token i.
    z [n, d]: log-odds of bit = 1; edit [n, d]: running sum; src [m, d]: source latent; all on the same scale."""
    out = []
    for a in range(0, z.shape[0], chunk):
        zi, ei = z[a:a + chunk, None].float(), edit[a:a + chunk, None].float()
        sign = torch.where(src[None].float() - ei > 0, 1.0, -1.0)
        out.append(F.logsigmoid(sign * zi).mean(-1))
    return torch.cat(out)


def standardise(s: torch.Tensor) -> torch.Tensor:
    """Remove the mean of every row and column (Sinkhorn ignores them anyway) and divide by the std: scales whose
    likelihoods are sharper do not dominate the average, and eps means the same on every image."""
    c = s - s.mean(1, keepdim=True) - s.mean(0, keepdim=True) + s.mean()
    return c / c.std().clamp_min(1e-8)


def sinkhorn(score: torch.Tensor, eps: float = 0.5, iters: int = 200) -> torch.Tensor:
    """Entropic transport plan [n, m] (sums to 1) between uniform marginals that maximises <plan, score>."""
    n, m = score.shape
    log_k = score.double() / eps
    log_a = -torch.log(torch.tensor(float(n), dtype=torch.float64, device=score.device))
    log_b = -torch.log(torch.tensor(float(m), dtype=torch.float64, device=score.device))
    f, g = log_k.new_zeros(n), log_k.new_zeros(m)
    for _ in range(iters):
        g = log_b - torch.logsumexp(log_k + f[:, None], 0)
        f = log_a - torch.logsumexp(log_k + g[None], 1)
    return torch.exp(log_k + f[:, None] + g[None]).float()


def likelihood_match(records: List[dict], src_latent: torch.Tensor, t_cells: torch.Tensor, s_cells: torch.Tensor,
                     grid: Tuple[int, int], patchify: bool, eps: float = 0.5, logits: str = 'raw') -> Dict[str, object]:
    """
    :param records: baseline_edit(..., record_scales=...)['records'] of the pose pass
    :param src_latent: source_latent()
    :param t_cells / s_cells: cells of the new object / of the source object on the common grid
    :param logits: 'raw' = target prompt only | 'cfg' = after guidance (temperature is never applied)
    :return: dict(per_scale: {si: raw scores [n, m]}, raw: their mean, score: mean of the standardised scores,
        plan [n, m], nearest [n] and balanced [n]: indices into s_cells, conf [n]: largest share of the row's plan)
    """
    if logits not in ('raw', 'cfg'):
        raise ValueError("logits must be 'raw' or 'cfg'")
    if not records:
        raise ValueError('no recorded scales')
    pos = centres(*grid, device=src_latent.device)
    per_scale, score = {}, 0.0
    for r in records:
        if r['sum'] is None:
            raise ValueError('scale 1 has no running sum: match later scales')
        h, w = r['hw']
        ci, cj = cell_index(pos[t_cells], h, w), cell_index(pos[s_cells], h, w)
        z = r['z_tgt'] if logits == 'raw' else r['cfg'] * r['z_tgt'] + (1 - r['cfg']) * r['z_null']
        edit = scale_tokens(r['sum'], (h, w), patchify)
        src = scale_tokens(src_latent, (h, w), patchify)
        s = pair_scores(z[ci], edit[ci], src[cj])
        per_scale[r['si']] = s
        score = score + standardise(s) / len(records)
    raw = sum(per_scale.values()) / len(per_scale)
    plan = sinkhorn(score, eps=eps)
    conf, balanced = (plan / plan.sum(1, keepdim=True).clamp_min(1e-12)).max(1)
    return dict(per_scale=per_scale, raw=raw, score=score, plan=plan, nearest=raw.argmax(1), balanced=balanced,
                conf=conf)


# ---------------------------------------------------------------------------------------------- controls and scores

def closest(target: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """Index of the candidate position closest to each target position."""
    return torch.cdist(target.float(), cand.float()).argmin(1)


def box_match(t_pos: torch.Tensor, s_pos: torch.Tensor, src_box, dst_box) -> torch.Tensor:
    """Control: the one affine map new box -> old box (what SRC_POS=box does), then the closest source cell."""
    a = torch.tensor(dst_box, device=t_pos.device, dtype=torch.float32)
    b = torch.tensor(src_box, device=t_pos.device, dtype=torch.float32)
    p = (t_pos - a[:2]) / (a[2:] - a[:2]).clamp_min(1e-6) * (b[2:] - b[:2]) + b[:2]
    return closest(p, s_pos)


def match_stats(match: torch.Tensor, s_pos: torch.Tensor, t_cells: torch.Tensor, grid: Tuple[int, int],
                ref: torch.Tensor = None, ref_ok: torch.Tensor = None, within: float = 0.2) -> dict:
    """
    used       fraction of the source cells that at least one new-object cell matches
    jump       median distance, in cells, between the matches of two neighbouring new-object cells (smooth map: ~1)
    err, hit   distance to the reference match ref as a fraction of the source object's diagonal: mean, and share
               below `within`; only cells where ref_ok
    """
    gh, gw = grid
    out = dict(used=float(match.unique().numel()) / max(s_pos.shape[0], 1), jump=float('nan'), err=float('nan'),
               hit=float('nan'))
    p = s_pos[match]
    where = torch.full((gh * gw,), -1, dtype=torch.long, device=match.device)
    where[t_cells] = torch.arange(len(t_cells), device=match.device)
    where = where.view(gh, gw)
    cell = torch.tensor([gh, gw], device=p.device, dtype=torch.float32)
    steps = []
    for a, b in ((where[:, :-1], where[:, 1:]), (where[:-1], where[1:])):
        ok = (a >= 0) & (b >= 0)
        steps.append(((p[a[ok]] - p[b[ok]]) * cell).norm(dim=-1))
    steps = torch.cat(steps)
    if steps.numel():
        out['jump'] = float(steps.median())
    if ref is not None:
        ok = torch.ones_like(match, dtype=torch.bool) if ref_ok is None else ref_ok
        if bool(ok.any()):
            half = 0.5 / cell
            diag = (s_pos.max(0).values - s_pos.min(0).values + 2 * half).norm()
            e = (p[ok] - s_pos[ref[ok]]).norm(dim=-1) / diag
            out['err'], out['hit'] = float(e.mean()), float((e <= within).float().mean())
    return out
