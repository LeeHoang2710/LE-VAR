"""Small numerical helpers usable without importing Infinity or flash-attn."""

import torch


def parse_indices(value: str, limit: int) -> list[int]:
    """Accept comma-separated indices or inclusive ranges, all zero-based."""
    if value.lower() == "all":
        return list(range(limit))
    found = set()
    for piece in value.split(","):
        piece = piece.strip()
        if "-" in piece:
            lo, hi = map(int, piece.split("-", 1))
            if lo > hi:
                raise ValueError(f"Descending range: {piece}")
            found.update(range(lo, hi + 1))
        else:
            found.add(int(piece))
    if not found or min(found) < 0 or max(found) >= limit:
        raise ValueError(f"Indices must be in 0..{limit - 1}: {value}")
    return sorted(found)


def blend_feature(source: torch.Tensor, target: torch.Tensor, weight: float) -> torch.Tensor:
    """Equation (13): source/target outputs at the same scale and layer."""
    if not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    if source.shape[1:] != target.shape[1:] or source.shape[0] != 1:
        raise ValueError(f"Source {tuple(source.shape)} and target {tuple(target.shape)} do not align")
    source = source.to(device=target.device, dtype=target.dtype)
    return target.lerp(source.expand_as(target), weight)


def mean_attention_rows(q: torch.Tensor, keys: torch.Tensor, scale: float,
                        chunk_size: int = 128) -> torch.Tensor:
    """Mean-over-heads attention from every current-scale query to all visible keys.

    Query chunks keep the full attention matrix off the GPU. The returned
    [query, key] matrix is fp16 on CPU, ready for a three-component PCA view.
    """
    if q.ndim != 4 or keys.ndim != 4 or q.shape[:2] != keys.shape[:2] or q.shape[-1] != keys.shape[-1]:
        raise ValueError(f"Unaligned query/key shapes: {tuple(q.shape)}, {tuple(keys.shape)}")
    if q.shape[0] != 1 or chunk_size < 1:
        raise ValueError("Expected one source image and a positive query chunk size")
    key_t = keys.float().transpose(-1, -2)
    rows = []
    for start in range(0, q.shape[2], chunk_size):
        scores = (q[:, :, start:start + chunk_size].float() @ key_t) * scale
        rows.append(scores.softmax(-1).mean(1).squeeze(0).to(device="cpu", dtype=torch.float16))
    return torch.cat(rows, dim=0)


class Injector:
    """Replace one module output at one zero-based scale and layer."""

    def __init__(self, model, source: torch.Tensor, scale: int, layer: int,
                 kind: str, weight: float):
        self.source, self.scale, self.layer = source, scale, layer
        self.kind, self.weight = kind, weight
        self.current_scale = -1
        block = model.unregistered_blocks[layer]
        self.pre = block.register_forward_pre_hook(self._pre, with_kwargs=True)
        self.post = getattr(block, kind).register_forward_hook(self._post)
        self.calls = 0

    def _pre(self, module, args, kwargs):
        self.current_scale = int(kwargs["scale_ind"])

    def _post(self, module, args, output):
        if self.current_scale != self.scale:
            return None
        self.calls += 1
        return blend_feature(self.source, output, self.weight)

    def close(self):
        self.pre.remove()
        self.post.remove()
