"""Ablate when retained-object editing switches from target samples to source delta.

The canvas, attention blocks, and source-KV schedule are held fixed. Only the
bit-update schedule changes: target-only, source-delta from scale 3, or a
switch to source-delta at scale 6 or 8.
"""

from pathlib import Path

from compare_levar_retained_scales import ScheduleVariant, main


SWITCH_VARIANTS = (
    ScheduleVariant('target_all_scales', True, 0.10),
    ScheduleVariant('source_delta_from_3', True, 0.10,
                    source_delta_min_log_odds=0.40, source_delta_start_scale=3),
    ScheduleVariant('source_delta_from_6', True, 0.10,
                    source_delta_min_log_odds=0.40, source_delta_start_scale=6),
    ScheduleVariant('source_delta_from_8', True, 0.10,
                    source_delta_min_log_odds=0.40, source_delta_start_scale=8),
)


if __name__ == '__main__':
    main(variants=SWITCH_VARIANTS,
         default_output=Path('results/levar_retained_delta_switch_b4_12'))
