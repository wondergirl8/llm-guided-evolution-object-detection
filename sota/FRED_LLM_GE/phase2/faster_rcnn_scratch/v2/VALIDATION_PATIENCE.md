# Validation-selected checkpoints for g05_slot4_p01

This is a separately frozen final-only experiment. It does not change historical
runs or their metrics. The user authorized training with the held-out validation
set after discussing test leakage.

- Model: g05_slot4_p01, width 1280, independent random initialization per seed.
- Seeds: 1–30; at most two one-GPU workers concurrently.
- Training: 152 official challenging-training sequences, every fifth frame (99,883 training images per epoch).
- Validation: the fixed 20 other official challenging-training sequences, step 10.
- Maximum: 50 epochs. Evaluate full training and validation mAP each epoch.
- Selection: highest validation mAP50:95; strict improvement, no minimum delta.
  Ties keep the earlier checkpoint. Five consecutive non-improving epochs stop
  training, including across allocation restarts.
- Testing: once per selected seed checkpoint, all 59 official challenging-test
  sequences, every released frame. No test curves or test-driven patience.

This recipe trains on 152 sequences, not all 172; it does not subsequently retrain
on 172. Reports explicitly identify the difference. Training-score computation
is an extra evaluation pass over all sampled training images and can substantially
increase runtime. Learning curves are evaluation-mode AP, not last-batch loss.
The last-batch training loss is retained separately, not presented as epoch mean.

`monitoring.py` orchestrates one resumable epoch at a time using unchanged batch
SGD. Before the next epoch, both scoring partitions must finish. Sequence caches
are bound to the exact epoch checkpoint. Scoring preserves training RNG state;
evaluation mode and no-grad protect parameters and BatchNorm running statistics.
Only one best checkpoint is needed, while latest SGD/optimizer/RNG state is retained
for exact resume. Historical best score and patience are reconstructed from the
atomic learning-curve history. Official-test caching resumes by sequence.

Per task: `learning_curves.json`, `learning_curves.csv`, `learning_curves.png`,
`epochs/NNN/{training,validation}.json` and sequence prediction caches, `best.pt`,
`training.pt`, `selection.json`, and eventually selected `model.pt` and test report.
PNG curves show training and validation AP50 and AP50:95 with selected epoch marked.
`reports/learning_curve_statistics.json` tracks per-epoch mean, sample SD and seed
counts as runs progress. Final seed statistics include selected and trained epochs.

Launch with a fresh tag:

```bash
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli launch \
  --tag faster_rcnn_scratch_YYYYMMDD_eot0_v2_final_g05s4_pat5 \
  --final-from /absolute/path/to/stopped/search --final-model g05_slot4_p01 \
  --final-epochs 50 --selection-generation 8 --validation-patience 5 --submit
```

## Patience-10 continuation (25 November 2026)

The user extended patience to 10 and requested continued training rather than
reinitialization. A fresh run freezes the new selection policy and explicitly
names the stopped patience-5 run via `--continue-from`. `continuation.py` checks
that data, dependencies, architecture, optimizer, epoch budget and protected
training code are identical. Only the patience/controller changes are allowed.
It preserves latest SGD weights, momentum, sample order/cursor and all RNG states,
plus the prior learning-curve observations and best validation checkpoint.
Checkpoint identities are explicitly migrated and both old/new file hashes are
recorded in `continuation.json`; the historical run is never modified.

Seed 1 continues from completed epoch 12, not from its epoch-7 best checkpoint or
from random initialization. Seed 2 retains its mid-epoch cursor. Existing
patience-5 selections and official-test predictions are not reused. Prior partial
test exposure is recorded in the new protocol and does not determine patience.
The already observed validation curve recomputes the patience counter with 10.
All 30 seeds retain the 50-epoch maximum and the same 152/20/59 split.

## Seed-1 patience-20 extension (27 November 2026)

A separate extension continues seed 1 from the latest epoch-25 SGD checkpoint,
including momentum and RNG, while retaining its epoch-15 best validation model.
Only this extension uses patience 20; seeds 2–30 retain patience 10. The maximum
remains 50. Earlier official-test exposure is recorded, and test scores never
enter checkpoint selection. New test prediction caches are not imported.

To retain the two-GPU limit, the user authorized temporarily pausing the other
seeds. Their pending CPU successor is held with `scontrol hold`, and USR1 signals
let the active supervisor/workers checkpoint and exit normally. The source run
has no STOP sentinel and remains resumable. Its frozen controller is unchanged.
After the seed-1 extension finishes and releases its GPU allocation, the new
controller automatically releases exactly the held source successor identified
in `resume_held_job` and `control/seed1_pat20_pause.json`. Explicit cancellation
or a new STOP sentinel prevents that release. `workflow_resumption.json` records
the outcome. This is reversible job holding, not cancellation/reinitialization.
