# Experiment results

The phase folders retain the original run layout beneath each stage. Percent changes in perplexity are relative to the second arm. Negative differences favour the first arm. Bootstrap intervals are in nats per label.

| Folder | Contents and scope |
|---|---|
| [stage1](stage1/) | Pilot and main direct-reader runs. [Main NLL](stage1/main/nll.json), QA, window losses, training traces, launch settings and environment. Stage 1 did not save per-token arrays here. |
| [phase2a](phase2a/phaseA/) | Probe and late-site screen. Two pairs finished. The third site has partial output. Includes strata, QA, budget and 10 NLL arrays. |
| [phase2c](phase2c/) | [Seed 71](phase2c/phaseC/) screens blocks 1, 3 and 7. [Seed 193](phase2c/phaseC-s193/) repeats block 3. Includes parity, selection, training traces, QA and 20 NLL arrays. |
| [phase2d/final](phase2d/final/phaseD/) | [Preregistered](../bridge/PREREG-2D.md) confirmation at block 3, seeds 311 and 457. [Primary result](phase2d/final/phaseD/primary.json), reference check, two-seed summaries, seed-311 adapter control, per-arm receipts and 18 NLL arrays across screen and confirmation. |
| [phase2e/snap1](phase2e/snap1/phaseE/) | Partial [follow-up](../bridge/PREREG-2E.md). The [primary comparison](phase2e/snap1/phaseE/primary.json) covers the two completed seed-311 arms. Includes QA, control drift, screen and confirmation losses, receipts and four NLL arrays. The remaining planned comparisons are unavailable. |

## Recompute both primary comparisons on CPU

Use the [CPU environment](../README.md#1-offline-cpu-checks) and run this from `bridge/`. It needs only the released results. The 2D calculation averages corresponding windows across the two seeds before resampling documents. The 2E calculation uses seed 311 on the same confirmation documents.

```python
from pathlib import Path
import json
import numpy as np
from experiment import summarize

def read(path):
    return json.loads(path.read_text())

d = Path('../results/phase2d/final/phaseD')
e = Path('../results/phase2e/snap1/phaseE')
seeds = [read(d / f'seed-{seed}/losses.json') for seed in (311, 457)]
metadata = seeds[0]['metadata']
assert metadata == seeds[1]['metadata']
paired = {arm: np.mean([r['losses'][arm] for r in seeds], axis=0)
          for arm in ('stitched', 'stitched-permuted')}
combined = {}
for arm in ('combined-real', 'qwen-only'):
    record = read(e / f'seed-311/{arm}/confirm-losses.json')
    assert record['metadata'] == metadata
    combined[arm] = record['means']
for folder, losses in ((d, paired), (e, combined)):
    primary = read(folder / 'primary.json')
    estimate = summarize(metadata, losses)['all']['paired'][primary['comparison']]
    print(primary['comparison'], estimate)
    for key, value in estimate.items():
        np.testing.assert_allclose(value, primary[key], rtol=1e-10, atol=1e-12)
```

## File integrity

The 52 NumPy files contain per-token negative log likelihoods, with one row per window and 256 columns. Load them with `numpy.load(path, allow_pickle=False)`. The JSON files preserve the original values, including public dataset IDs and article credits. Some strings use Unicode escapes. Historical SHA-256 receipts cover the original file bytes and source code, so they may differ from the public serialization and edited paths. Checkpoints and prepared text are excluded. A historical receipt alone cannot reconstruct a checkpoint.
