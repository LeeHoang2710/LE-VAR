# Source-KV identity diagnostic

The dog switch-point pilot shows why a bit-rule handoff did not solve identity
preservation. At scale 6, `source_delta_from_6` wrote 62.4% of image cells but
flipped only 7.1% of all bits, so most written bits came from the standing
source. At scale 8, `source_delta_from_8` wrote 15.5% of cells and flipped only
1.8% of all bits. Source residual bits carry pose as well as appearance;
reintroducing them creates ghosting or pulls the dog toward standing.
The adaptive target region also shrank from 15.5% of the image at scale 8 to
7.0% at scale 13 in the target-sampling run. It is a change-support mask,
not a reliable mask of the entire new dog; routing identity through it can
miss much of the object.

This diagnostic asks a narrower question before another editing change:
**does the current source-object KV pathway actually affect target queries?**
The editor now records its effective attention-output mixing coefficient,
averaged over active edit queries and participating transformer blocks, as
`source_retain_gate_mean` and its maximum as `source_retain_gate_max` in each
`metrics.json` scale step. This measurement does not alter the generated image.

Run one dog case on Vast, using the existing packages and weights:

```bash
cd /workspace/LE-VAR
git switch test-query
git pull --ff-only origin test-query
python scripts/probe_levar_source_kv.py --indices 1 --seeds 0 \
  --output results/levar_source_kv_gate_probe_dog
```

Read the gate values for scales 3–8:

```bash
python - <<'PY'
import json
p = 'results/levar_source_kv_gate_probe_dog/staged_source_kv/001_seed0/metrics.json'
for s in json.load(open(p))['scale_steps']:
    if 3 <= s['scale'] <= 8:
        print(s['scale'], s['source_object_weight'],
              s['source_retain_gate_mean'], s['source_retain_gate_max'])
PY
```

The configured weights are upper bounds: 0.10 at scales 3–4 and 0.30 from
scale 5. If the effective mean gate is near zero, the current matching rule
rarely supplies source appearance. If the gate is substantial while identity
still changes, the problem is which source features are transferred and where,
not simply the weight. Neither outcome proves that raising the weight will
preserve identity without harming the new pose.
