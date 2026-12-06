# Teammate handoff: g05_slot4_p01, seeds 5–10, fixed 15 epochs

Use the updated `faster-r-cnn-implementation` branch. Pull the latest commit
before using `--final-seeds`, `--training-subset`, or `--epoch-losses`.
No jobs were launched when this guide was prepared. Coordinate with the owner
before submitting: the existing experiments have a two-GPU total limit. This
launcher limits its own run to two GPUs, not all independent experiments globally.

## Model and meaning of this run

Architecture: `g05_slot4_p01` (exact spelling), 28,957,013 parameters, selected from
the 1280-resolution evolution archive through generation 8. ResNet-50 stays
architecturally fixed but its weights are trained. FPN 128 channels; RPN 256
channels / 2 convolutions; anchor scale [8], ratios [0.5,1,2]; RoI size 7, sampling
ratio 2; box-head width 512. Input width 1280, aspect ratio preserved.

Repository root:
`/storage/ice1/3/8/mgrushina3/llm-guided-evolution-object-detection`

Published model folder (branch `faster-r-cnn-implementation`, commit e3796f47b):
https://github.com/wondergirl8/llm-guided-evolution-object-detection/tree/faster-r-cnn-implementation/sota/FRED_LLM_GE/phase2/faster_rcnn_scratch/selected_model/g05_slot4_p01

New repository-relative model location:
`sota/FRED_LLM_GE/phase2/faster_rcnn_scratch/selected_model/g05_slot4_p01/`

Files: source.py (architecture), model.pt.part01 and model.pt.part02 (split
historical checkpoint), restore_checkpoint.py, resolved.json, result.json and
provenance.json. GitHub rejected new LFS objects in this public fork, so the
checkpoint is stored as two regular files.

To restore the historical checkpoint after downloading/cloning the model folder:

```bash
cd /storage/ice1/3/8/mgrushina3/llm-guided-evolution-object-detection
python sota/FRED_LLM_GE/phase2/faster_rcnn_scratch/selected_model/g05_slot4_p01/restore_checkpoint.py
```

The script reconstructs model.pt in that folder and verifies its original SHA-256.
This is the 20-epoch search checkpoint with seed 0, not seed 1's final model.
Restoration is optional for the fresh-seed training below: reuse source.py's
architecture, but DO NOT load model.pt, any best.pt, or a pretrained backbone.
Every seed 5–10 must start from independent random weights. A timeout resumes
only that same seed's own training.pt, including optimizer and RNG state.

IMPORTANT: pull the latest faster-r-cnn-implementation branch for the logging
implementation. A new clone still lacks the ignored fred_runs source archive,
verified dataset exports and local virtual environments. Arrange read access to
those artifacts and provision the matching environment before launch. Downloading
the model folder alone is not enough to reproduce the full runner.

The launcher still reads architecture/fitness provenance from the stopped search
run named by --final-from. That source archive must remain available on PACE:
`fred_runs/faster_rcnn_scratch_20261115_eot0_v2_1280procedure/`.
The new selected_model folder is the portable published copy; it does not replace
this provenance archive or become a pretrained initialization path.

## Frozen recipe

- Seeds: 5,6,7,8,9,10; six independent trainings.
- Exactly 15 epochs per seed; no patience or best-epoch selection.
- Train: 152 official challenging-training sequences, every fifth frame;
  99,883 sampled images per epoch.
- Hold out the same 20 sequences: 4,14,31,44,52,61,72,95,117,125,134,145,
  154,163,171,184,200,209,218,226. Their existing validation export uses step 10.
  This fixed-budget command does not score validation each epoch; it trains
  for 15 epochs and scores the official test checkpoint afterward.
- Test: all 59 official challenging-test sequences, every released frame,
  only after training epoch 15 completes. Save predictions and AP reports.
- Batch 2; SGD lr .0025, momentum .9, weight decay .0001.
- Unfrozen backbone; norm_eval=True, trainable BatchNorm affine parameters.
- Released event frames; retain clipped-box annotations and original-pixel
  evaluation coordinates.

This intentionally matches the current 152/20 monitoring experiment's training
membership, not the earlier all-172 fixed-budget final recipe. It also differs
from the evolution search's every-50th-frame training. The 15-epoch budget was
chosen using earlier validation curves; do not adjust it from these test scores.
Physical Hugging Face folder names train/test do not determine official split
membership. Keep the resolver and pinned exports; do not move sequences by folder.

## Commands

Run on a login node with read access to the source run/data/environment, write
access to the shared checkout's fred_runs directory, and Slurm submission access.
The supervisor and workers, not the login node, perform training/inference.

```bash
cd /storage/ice1/3/8/mgrushina3/llm-guided-evolution-object-detection

TASK_ROOT="$PWD"
SOURCE_RUN="$TASK_ROOT/fred_runs/faster_rcnn_scratch_20261115_eot0_v2_1280procedure"
RUN_TAG="faster_rcnn_scratch_$(date +%Y%m%d)_eot0_v2_g05s4_seeds5to10_ep15_$(date +%H%M%S)"
RUN_DIR="$TASK_ROOT/fred_runs/$RUN_TAG"

# Preview only: does not submit jobs.
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli launch \
  --tag "$RUN_TAG" --final-from "$SOURCE_RUN" \
  --final-model g05_slot4_p01 --selection-generation 8 \
  --final-epochs 15 --final-seeds 5 6 7 8 9 10 --training-subset 152

# After coordinating GPU capacity, submit exactly this recipe.
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli launch \
  --tag "$RUN_TAG" --final-from "$SOURCE_RUN" \
  --final-model g05_slot4_p01 --selection-generation 8 \
  --final-epochs 15 --final-seeds 5 6 7 8 9 10 --training-subset 152 --submit

# Verify the frozen recipe before interpreting results.
.venv/bin/python - "$RUN_DIR" <<'PY'
import json,pathlib,sys
r=pathlib.Path(sys.argv[1]);p=json.loads((r/'protocol.json').read_text())
assert p['final_seeds']==[5,6,7,8,9,10] and p['final_epochs']==15
assert len(p['final_train'])==152 and len(p['validation'])==20 and len(p['test'])==59
assert p['final_train_frame_step']==5 and p['test_frame_step']==1
assert p['widths']==[1280] and 'epoch_monitoring' not in p
assert p['selected_architecture']['search_id']=='g05_slot4_p01'
assert not ({str(x[0]) for x in p['final_train']} & {str(x[0]) for x in p['validation']})
print('Verified fixed 15-epoch seed-5–10 recipe:',r)
PY

squeue -u "$USER"
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli status --run "$RUN_DIR"

# Recover only if no supervisor remains scheduled. This is idempotent.
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli resume --run "$RUN_DIR"
```

Always use an absolute RUN_DIR. Keep the printed path in your notes; reconstruct
it in later terminal sessions. Launch once per fresh tag, then resume that run;
do not launch a new tag after every timeout. Do not use --continue-from,
--validation-patience or --only-seed for this independent fixed-budget experiment.
The supervisor pre-arms CPU continuation jobs; workers request at most eight
hours and checkpoint before expiry. Resume preserves the exact next batch.
Explicit stop is permanent cancellation, not a normal timeout/recovery command.

## Outputs and completion checks

Tasks are `tasks/final_000_s05` through `tasks/final_000_s10` under RUN_DIR.
Each contains source.py, resolved.json, progress.json, training.pt (latest SGD
resume state), model.pt (completed epoch-15 weights), result.json and
held_out_reports/<task>_evaluation.json. predictions/ holds sequence caches.
logs/ contains Slurm output. protocol.json, manifest.json and authorization.json
pin data, code, environments, seeds, architecture and recipe.

For every seed, require result.json status complete, selected_epoch=15,
trained_epochs=15, 28,957,013 parameters and the report's full expected test-sample
coverage. Failed or partial results do not count as completed samples. Once all
six finish, reports/final_seed_samples.csv and final_seed_statistics.json contain
per-seed official-test AP50/AP50:95, mean, sample SD and 95% mean confidence
intervals. Report the six individual scores as well as the summary. These are
fixed-budget seed replications, not a controlled architecture-improvement claim
without a matched stock baseline. No new evolutionary search is launched.
