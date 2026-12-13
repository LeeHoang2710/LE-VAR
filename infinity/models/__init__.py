"""Infinity model exports, with transformer dependencies loaded on demand."""

import torch


alias_dict = {f'd{d}': f'infinity_d{d}' for d in range(6, 42, 2)}
alias_dict_inv = {value: key for key, value in alias_dict.items()}

__all__ = (
    'Infinity', 'sample_with_top_k_top_p_also_inplace_modifying_logits_',
    'alias_dict', 'alias_dict_inv',
)

def _ex_repr(self):
    return ', '.join(
        f'{k}=' + (f'{v:g}' if isinstance(v, float) else str(v))
        for k, v in vars(self).items()
        if not k.startswith('_') and k != 'training'
        and not isinstance(v, (torch.nn.Module, torch.Tensor))
    )
def _load_transformer():
    # VAE-only imports must not load timm or the FlashAttention-based transformer.
    from timm.loss import SoftTargetCrossEntropy
    from timm.models.layers import DropPath
    from .infinity import Infinity, sample_with_top_k_top_p_also_inplace_modifying_logits_

    for clz in (torch.nn.CrossEntropyLoss, SoftTargetCrossEntropy):
        if hasattr(clz, 'extra_repr'):
            clz.extra_repr = _ex_repr
        else:
            clz.__repr__ = lambda self: f'{type(self).__name__}({_ex_repr(self)})'
    DropPath.__repr__ = lambda self: f'{type(self).__name__}(...)'
    globals().update({
        'Infinity': Infinity,
        'sample_with_top_k_top_p_also_inplace_modifying_logits_':
            sample_with_top_k_top_p_also_inplace_modifying_logits_,
        'SoftTargetCrossEntropy': SoftTargetCrossEntropy,
        'DropPath': DropPath,
    })


def __getattr__(name):
    if name in ('Infinity', 'sample_with_top_k_top_p_also_inplace_modifying_logits_',
                'SoftTargetCrossEntropy', 'DropPath'):
        _load_transformer()
        return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
