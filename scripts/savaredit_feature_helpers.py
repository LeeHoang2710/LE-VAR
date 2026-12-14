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
