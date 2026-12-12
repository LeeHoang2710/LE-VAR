"""Test source-compatible bit replay while retaining the corrected pose canvas.

The new variant differs from staged_source_kv only by replaying source bits
that the target model already favors, starting at scale 6.
"""

from pathlib import Path

from compare_levar_retained_scales import ScheduleVariant, VARIANTS, main


IDENTITY_VARIANTS = VARIANTS + (
    ScheduleVariant('staged_replay', True, 0.10, 0.60),
)


if __name__ == '__main__':
    main(variants=IDENTITY_VARIANTS,
         default_output=Path('results/levar_retained_identity_replay_b4_12'))
