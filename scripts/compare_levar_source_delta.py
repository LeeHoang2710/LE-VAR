"""Test source-centric bit updates at scales 3-13 with the pose canvas fixed.

The new variant differs from staged_source_kv only in how written bits are
selected. It changes source bits only when target-vs-null text evidence under
the same edited prefix strongly favors the opposite bit.
"""

from pathlib import Path

from compare_levar_retained_scales import ScheduleVariant, VARIANTS, main


SOURCE_DELTA_VARIANTS = VARIANTS + (
    ScheduleVariant('staged_source_delta', True, 0.10, None, 0.40),
)


if __name__ == '__main__':
    main(variants=SOURCE_DELTA_VARIANTS,
         default_output=Path('results/levar_retained_source_delta_b4_12'))
