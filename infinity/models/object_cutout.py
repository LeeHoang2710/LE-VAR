"""Optional: sharpen the attention outline of the drawn object with a frozen SAM 2 model."""
import numpy as np
import torch
import torch.nn.functional as F


class Cutout:
    def __init__(self, path):
        from transformers import Sam2Model, Sam2Processor
        self.processor = Sam2Processor.from_pretrained(path, local_files_only=True)
        self.model = Sam2Model.from_pretrained(path, local_files_only=True).eval()

    @torch.no_grad()
    def __call__(self, image, outline, attention):
        """image [H,W,3] uint8; outline (0/1) and attention (0..1) on any grid.
        Returns a [H,W] 0/1 mask, or None if SAM 2 disagrees with the outline."""
        H, W = image.shape[:2]
        up = lambda m: F.interpolate(torch.as_tensor(m)[None, None].float(), size=(H, W), mode='bilinear')[0, 0]
        out = up(outline) > 0.5
        if not bool(out.any()):
            return None
        ys, xs = out.nonzero().T
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        att, pts = up(attention) * out, []
        for _ in range(4):                                       # strongest, well separated points
            k = int(att.argmax())
            y, x = k // W, k % W
            if float(att[y, x]) <= 0:
                break
            pts.append([x, y])
            r = max(8, int(0.12 * max(box[2] - box[0], box[3] - box[1])))
            att[max(0, y - r):y + r, max(0, x - r):x + r] = 0
        att = up(attention) * out
        strong = att > 0.6 * att.max()
        rim = F.max_pool2d(out[None, None].float(), 31, 1, 15)[0, 0].bool() & ~out
        best, best_score = None, 0.0
        for boxes in ([[box]], None):
            inp = self.processor(images=image.copy(), input_points=[[pts]],
                                 input_labels=[[[1] * len(pts)]], input_boxes=boxes,
                                 return_tensors='pt').to(next(self.model.parameters()).device)
            with torch.autocast('cuda', enabled=False):
                res = self.model(**inp, multimask_output=True)
            masks = self.processor.post_process_masks(res.pred_masks.cpu(), inp['original_sizes'].cpu())[0][0]
            for m, q in zip(masks, res.iou_scores[0, 0]):
                m = self._clean(m > 0, out)
                area = float(m.sum())
                if area == 0:
                    continue
                recall = float((m & strong).sum()) / max(1.0, float(strong.sum()))
                inside = float((m & out).sum()) / area
                # the outline is a little too wide: a mask that follows its rim is background
                edge = float((m & rim).sum()) / max(1.0, float(rim.sum()))
                cover = float((m & out).sum()) / float(out.sum())      # whole object, not one part
                score = float(q) * recall * inside * (1 - edge) * cover ** 0.5
                if score > best_score:
                    best, best_score = m, score
        return best.float() if best_score > 0.25 else None

    @staticmethod
    def _clean(m, out):
        """Fill holes and drop crumbs smaller than 5 % of the largest part."""
        from scipy.ndimage import binary_fill_holes, binary_opening, label
        a = binary_opening(m.numpy(), iterations=2)
        lab, n = label(a)
        if n == 0:
            return torch.zeros_like(m)
        size = np.bincount(lab.ravel())
        size[0] = 0
        return torch.from_numpy(binary_fill_holes(np.isin(lab, np.nonzero(size > 0.05 * size.max())[0])))


def fill_gaps(mask, image, empty, outline, reach=0.04, differs=8.0):
    """Give a cutout back the pieces the segmenter left out (a collar between head and body).

    The draft was drawn on a known empty background, so a pixel belongs to the object if it lies in a gap of the
    cutout, inside the attention outline, and differs from that background. mask [H,W] 0/1; image, empty
    [H,W,3] 0..255; outline on any grid. reach: widest gap, share of the image width."""
    H, W = mask.shape
    r, k = max(1, int(round(reach * W / 2))), max(1, W // 128)
    box = lambda z, q: F.avg_pool2d(z, 2 * q + 1, 1, q, count_include_pad=False)
    grow = lambda z, q: F.max_pool2d(F.max_pool2d(z, (2 * q + 1, 1), 1, (q, 0)), (1, 2 * q + 1), 1, (0, q))
    m = mask[None, None].float()
    pad = F.pad(m, [r] * 4)
    closed = (1 - grow(1 - grow(pad, r), r))[..., r:-r, r:-r]
    diff = box((image - empty).permute(2, 0, 1)[None].float(), k).abs().mean(1, keepdim=True) > differs
    near = F.interpolate(torch.as_tensor(outline)[None, None].to(m), size=(H, W), mode='bilinear') > 0.3
    new = closed * diff * near * (1 - m)
    new = grow(1 - grow(1 - new, k // 2 + 1), k // 2 + 1)         # no crumbs
    return torch.maximum(m, new)[0, 0]


def whole(mask, source, small=0.02):
    """Drop loose pieces: the object has no more separate parts than the source object had. Both [H,W] 0/1."""
    from scipy.ndimage import label
    lab, n = label(source.cpu().numpy() > 0.5)
    size = np.bincount(lab.ravel())[1:]
    parts = max(1, int((size > small * max(1, size.sum())).sum())) if n else 1
    lab, n = label(mask.cpu().numpy() > 0.5)
    if n <= parts:
        return mask
    size = np.bincount(lab.ravel())
    size[0] = 0
    return mask * torch.from_numpy(np.isin(lab, np.argsort(size)[-parts:])).to(mask)
