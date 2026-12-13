"""Visualize what the Infinity VAE retains after each encoded residual scale."""

import json
from pathlib import Path
import textwrap

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms.functional import to_pil_image


def _pil_from_model_image(tensor):
    return to_pil_image(tensor[0].detach().float().add(1).div(2).clamp(0, 1).cpu())


@torch.inference_mode()
def save_reencoded_scales(vae, source: torch.Tensor, target: torch.Tensor,
                          vae_schedule, output: Path, *, prompt: str,
                          given_mask: Image.Image, case_label: str,
                          method_label: str = 'CPAM-SD1.5',
                          thumb_size=256):
    """Encode each final image independently; decode cumulative R1..Rk.

    These are VAE reconstructions of the *finished* source and edit, not the
    autoregressive generation trajectory. Both images use one VAE schedule.
    """
    output.mkdir(parents=True, exist_ok=True)
    if source.shape != target.shape or source.shape[0] != 1:
        raise ValueError('Source and target must be one image with the same shape')
    if not vae_schedule or any(t != 1 for t, _, _ in vae_schedule):
        raise ValueError('Expected an image (T=1) VAE scale schedule')
    if not prompt.strip() or given_mask.size != (source.shape[-1], source.shape[-2]):
        raise ValueError('Prompt must be nonempty and given mask must match the image')
    given_mask.convert('L').save(output / 'given_mask.png')
    latent_shape = vae_schedule[-1]
    summaries = {}
    for role, image in (('source', source), ('target', target)):
        image = image.detach().float().clamp(-1, 1)
        _pil_from_model_image(image).save(output / f'{role}.png')
        _, _, _, bit_indices, _, _ = vae.encode(image, scale_schedule=vae_schedule)
        if len(bit_indices) != len(vae_schedule):
            raise ValueError(f'{role}: VAE returned {len(bit_indices)} bit scales, '
                             f'expected {len(vae_schedule)}')
        summed_codes = None
        last_reconstruction = None
        for scale, (bits, shape) in enumerate(zip(bit_indices, vae_schedule), 1):
            if tuple(bits.shape[2:4]) != tuple(shape[1:]):
                raise ValueError(f'{role}: bit grid at scale {scale} is misaligned')
            codes = vae.quantizer.lfq.indices_to_codes(bits, label_type='bit_label')
            upsampled = F.interpolate(codes, size=latent_shape,
                                      mode=vae.quantizer.z_interplote_up)
            summed_codes = upsampled if summed_codes is None else summed_codes + upsampled
            reconstruction = vae.decode(summed_codes.squeeze(-3)).float()
            last_reconstruction = reconstruction
            tile = _pil_from_model_image(reconstruction)
            tile.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
            tile.save(output / f'{role}_scale_{scale:02d}.png')
        _pil_from_model_image(last_reconstruction).save(output / f'{role}_reconstruction.png')
        mse = torch.mean((last_reconstruction - image) ** 2).item()
        summaries[role] = {'mse_model_range': mse, 'scale_count': len(bit_indices)}

    tile = 144
    label_width = 90
    mask_width = tile
    stage_start = label_width + mask_width
    prompt_lines = textwrap.wrap(f'Target prompt: {prompt}', width=125,
                                 break_long_words=False, break_on_hyphens=False)
    header_height = 52 + 18 * len(prompt_lines)
    sheet = Image.new('RGB', (stage_start + tile * len(vae_schedule),
                              header_height + 2 * tile), 'white')
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 7), f'{case_label} | {method_label} result re-encoded with Infinity VAE',
              fill='black')
    for line, value in enumerate(prompt_lines):
        draw.text((8, 27 + line * 18), value, fill='black')
    for scale in range(1, len(vae_schedule) + 1):
        draw.text((stage_start + (scale - 1) * tile + 8, header_height - 22),
                  f'scale {scale}', fill='black')
    draw.text((label_width + 8, header_height + 12), 'Given mask', fill='black')
    mask_tile = ImageOps.fit(given_mask.convert('RGB'), (tile, tile),
                             method=Image.Resampling.NEAREST)
    sheet.paste(mask_tile, (label_width, header_height + tile // 2))
    for row, role in enumerate(('source', 'target')):
        y = header_height + row * tile
        draw.text((8, y + 14), role, fill='black')
        for scale in range(1, len(vae_schedule) + 1):
            stage = Image.open(output / f'{role}_scale_{scale:02d}.png').convert('RGB')
            stage = ImageOps.fit(stage, (tile, tile), method=Image.Resampling.LANCZOS)
            sheet.paste(stage, (stage_start + (scale - 1) * tile, y))
    sheet.save(output / 'reencoded_scales.png')
    (output / 'reencode_metrics.json').write_text(json.dumps({
        'meaning': 'VAE encode of each completed image; column k decodes R1+...+Rk',
        'vae_schedule': [list(shape) for shape in vae_schedule],
        'reconstruction': summaries,
    }, indent=2))
