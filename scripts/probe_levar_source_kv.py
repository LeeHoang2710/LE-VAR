"""Measure how strongly source-object KV actually contributes to one edit.

This is diagnostic only: the staged source-KV image and sampling schedule are
unchanged. Per-scale metrics record the effective gate over active edit queries.
"""

from pathlib import Path

from compare_levar_retained_scales import ScheduleVariant, main


if __name__ == '__main__':
    main(variants=(ScheduleVariant('staged_source_kv', True, 0.10),),
         default_output=Path('results/levar_source_kv_gate_probe'))
