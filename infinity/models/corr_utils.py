"""DINOv2 dense correspondence helpers for edit1.

The DINOv2 model is only used as a frozen semantic feature extractor:
    source image  -> patch features -> source object patches (M_0)
    coarse edited -> patch features
    for each target patch, find the top-k source object patches with the highest cosine similarity.

`cpam_editor.py` uses the resulting normalized source coordinates to gather source-row K/V features
from the correct object part (head <-> head, body <-> body) even when the target pose moved.

Nothing here is trained; all functions are inference-only and can run on CPU for tests.
"""
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_DINO_CACHE: Dict[str, tuple] = {}
_DINO_MEAN = (0.485, 0.456, 0.406)
_DINO_STD = (0.229, 0.224, 0.225)


def _as_rgb_pil(image) -> Image.Image:
    """Accept PIL, uint8/float numpy HxWx3, or torch tensor (3xHxW / HxWx3 / 1x3xHxW) -> RGB PIL."""
    if isinstance(image, Image.Image):
        return image.convert('RGB')
    if torch.is_tensor(image):
        t = image.detach().float().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[-1] != 3:
            t = t.permute(1, 2, 0)
        if float(t.min()) < 0.0:
            t = (t + 1.0) / 2.0
        if float(t.max()) <= 1.5:
            t = t * 255.0
        arr = t.clamp(0, 255).to(torch.uint8).numpy()
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            a = arr.astype(np.float32)
            if float(a.min()) < 0.0:
                a = (a + 1.0) / 2.0
            if float(a.max()) <= 1.5:
                a = a * 255.0
            arr = a.clip(0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return Image.fromarray(arr, mode='RGB')


def _load_dino(model_name: str, device: torch.device):
    key = f'{model_name}|{device}'
    if key not in _DINO_CACHE:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(model_name)
        model = model.to(device).eval()
        patch_size = int(getattr(model.config, 'patch_size', 14))
        _DINO_CACHE[key] = (model, patch_size)
    return _DINO_CACHE[key]


@torch.no_grad()
def extract_dino_features(image, model_name: str = 'facebook/dinov2-base',
                          device: Optional[torch.device] = None, size: int = 448) -> torch.Tensor:
    """Frozen DINOv2 dense patch features, L2-normalized, shape [gh, gw, C].

    The longest side is resized to `size` (rounded to a multiple of the ViT patch size) while preserving
    aspect ratio, so a 448px input gives a 32x32 patch grid for square images.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif not isinstance(device, torch.device):
        device = torch.device(device)
    model, patch_size = _load_dino(model_name, device)
    pil = _as_rgb_pil(image)
    w, h = pil.size
    long_side = max(patch_size, int(size // patch_size) * patch_size)
    if h >= w:
        nh = long_side
        nw = max(patch_size, int(round(w / h * nh / patch_size)) * patch_size)
    else:
        nw = long_side
        nh = max(patch_size, int(round(h / w * nw / patch_size)) * patch_size)
    pil = pil.resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    mean = np.asarray(_DINO_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(_DINO_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, enabled=False):
        try:
            out = model(pixel_values=x, interpolate_pos_encoding=True)
        except TypeError:
            out = model(pixel_values=x)
    gh, gw = nh // patch_size, nw // patch_size
    tokens = out.last_hidden_state[:, -gh * gw:]                  # drop CLS / register tokens at the front
    feats = tokens.reshape(gh, gw, -1).float()
    feats = F.normalize(feats, dim=-1, eps=1e-12)
    return feats


@torch.no_grad()
def compute_correspondence(feats_tgt: torch.Tensor, feats_src: torch.Tensor,
                           src_mask_patch: torch.Tensor, topk: int = 4) -> Dict[str, torch.Tensor]:
    """Match every target DINO patch to top-k source object patches.

    :param feats_tgt: [Th, Tw, C] normalized target/edited features
    :param feats_src: [Sh, Sw, C] normalized source features
    :param src_mask_patch: [Sh, Sw] bool/float mask of source-object candidate patches (M_0)
    :return dict: coords [Th*Tw, k, 2] normalized source patch-centre (y, x) in [0, 1];
                  sims [Th*Tw, k] cosine similarities; tgt_grid [Th, Tw]; src_grid [Sh, Sw]
    """
    th, tw = feats_tgt.shape[0], feats_tgt.shape[1]
    sh, sw = feats_src.shape[0], feats_src.shape[1]
    src_mask = src_mask_patch.to(device=feats_src.device)
    if src_mask.shape != (sh, sw):
        src_mask = F.interpolate(src_mask.float()[None, None], size=(sh, sw), mode='area')[0, 0]
    cand = src_mask.reshape(-1) > 0.5
    if not bool(cand.any()):
        cand = torch.ones(sh * sw, device=feats_src.device, dtype=torch.bool)
    flat_idx = torch.nonzero(cand, as_tuple=True)[0]
    ys, xs = flat_idx // sw, flat_idx % sw
    coords = torch.stack(((ys.float() + 0.5) / sh, (xs.float() + 0.5) / sw), dim=-1)   # [M, 2]
    src_feats = feats_src.reshape(sh * sw, -1)[ys * sw + xs].float()                   # [M, C]
    src_feats = F.normalize(src_feats, dim=-1, eps=1e-12)
    tgt_feats = feats_tgt.reshape(th * tw, -1).float()
    tgt_feats = F.normalize(tgt_feats, dim=-1, eps=1e-12)
    sim_all = tgt_feats @ src_feats.T                                                  # [P, M]
    k = max(1, min(int(topk), src_feats.shape[0]))
    vals, idx = torch.topk(sim_all, k=k, dim=1)
    match_coords = coords[idx]                                                         # [P, k, 2]
    return dict(coords=match_coords, sims=vals,
                tgt_grid=torch.tensor([th, tw], dtype=torch.long),
                src_grid=torch.tensor([sh, sw], dtype=torch.long))


@torch.no_grad()
def grid_matches(corr: Dict[str, torch.Tensor], h: int, w: int, hs: int, ws: int) -> Dict[str, torch.Tensor]:
    """Map a token grid (h, w) through the DINO correspondence to source token flat indices on (hs, ws).

    Returns src_idx [h*w, k] long (flat index on the hs x ws source grid) and sims [h*w, k].
    """
    coords = corr['coords']                                   # [Th*Tw, k, 2]
    sims = corr['sims']                                       # [Th*Tw, k]
    tg = corr['tgt_grid'].to(device=coords.device).tolist()
    th, tw = int(tg[0]), int(tg[1])
    k = coords.shape[1]
    dev = coords.device
    y = torch.arange(h, device=dev, dtype=torch.float32)
    x = torch.arange(w, device=dev, dtype=torch.float32)
    ty = torch.floor((y + 0.5) / h * th).long().clamp(0, th - 1)
    tx = torch.floor((x + 0.5) / w * tw).long().clamp(0, tw - 1)
    flat = (ty[:, None] * tw + tx[None, :]).reshape(-1)       # [h*w]
    tok_coords = coords.reshape(th * tw, k, 2)[flat]          # [h*w, k, 2]
    tok_sims = sims.reshape(th * tw, k)[flat]                 # [h*w, k]
    sy = torch.floor(tok_coords[..., 0] * hs).long().clamp(0, hs - 1)
    sx = torch.floor(tok_coords[..., 1] * ws).long().clamp(0, ws - 1)
    src_idx = sy * ws + sx                                    # [h*w, k]
    return dict(src_idx=src_idx, sims=tok_sims)


@torch.no_grad()
def fill_vacated_latent(summed: torch.Tensor, fill_mask: torch.Tensor, known_mask: torch.Tensor,
                        reference: Optional[torch.Tensor] = None, iters: int = 64) -> torch.Tensor:
    """Fill old-pose latent cells from surrounding known background latent cells (normalized propagation).

    :param summed: [1, d, 1, fh, fw] or [1, d, fh, fw] latent running sum to edit
    :param fill_mask: [fh, fw] bool/float cells to replace (M_0 \\ T, old pose)
    :param known_mask: [fh, fw] bool/float clean background cells (outside M_0)
    :param reference: latent to take known background values from (defaults to summed)
    :param iters: propagation steps (3x3 neighbourhood averages)
    :return: same shape/dtype as summed, with fill_mask cells replaced by propagated background
    """
    if summed is None:
        return summed
    single = summed.ndim == 5
    x = summed.squeeze(-3) if single else summed                 # [1, d, fh, fw]
    if reference is None:
        ref = x
    else:
        ref = reference.squeeze(-3) if reference.ndim == 5 else reference
        ref = ref.to(device=x.device)
    fh, fw = x.shape[-2], x.shape[-1]
    fill = fill_mask.to(device=x.device).float()
    if fill.shape != (fh, fw):
        fill = F.interpolate(fill[None, None], size=(fh, fw), mode='area')[0, 0]
    fill = fill > 0.5
    known = known_mask.to(device=x.device).float()
    if known.shape != (fh, fw):
        known = F.interpolate(known[None, None], size=(fh, fw), mode='area')[0, 0]
    known = (known > 0.5) & ~fill
    if not bool(fill.any()) or not bool(known.any()):
        return summed
    ref_f = ref.float()
    val = ref_f * known[None, None]
    wt = known.float()                                            # [fh, fw]
    unsolved = fill.clone()
    for _ in range(max(1, int(iters))):
        w = wt[None, None]
        num = F.avg_pool2d(val * w, 3, stride=1, padding=1)
        den = F.avg_pool2d(w, 3, stride=1, padding=1)
        upd = unsolved & (den[0, 0] > 1e-8)
        if not bool(upd.any()):
            break
        new = num / den.clamp_min(1e-8)
        val = torch.where(upd[None, None], new, val)
        wt = torch.where(upd, torch.ones_like(wt), wt)
        unsolved = unsolved & ~upd
    if bool(unsolved.any()):
        denom = known.float().sum().clamp_min(1.0)
        mean = (ref_f * known[None, None]).sum(dim=(2, 3), keepdim=True) / denom
        val = torch.where(unsolved[None, None], mean, val)
    out = torch.where(fill[None, None], val.to(x.dtype), x)
    return out.unsqueeze(-3) if single else out
