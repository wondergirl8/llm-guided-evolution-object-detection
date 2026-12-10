# Faster R-CNN V2

Separate, frozen-source experiments with 20-epoch scratch training and input
width genes 640/960/1280. V1 source representations remain supported unchanged.
The shared SGD helper accepts optional batch-progress callbacks; old callers
retain their original epoch-level behavior.

## First Rollout

Search trains on 152 official challenging-training sequences, every fifth
frame; validation holds out the same 20 official-training sequences, every
tenth frame. Native-size verified exports are reused lazily. No test frames
are accessed during search.

After GPU smoke at all widths plus the largest legal configuration, run nine
stock baselines (three widths, seeds 0/1/2), then five LLM variants. The three
seed-zero stock runs plus five variants form eight unique initial candidates.
This is 14 twenty-epoch training evaluations, not merely eight GPU jobs.
The workflow stops at `awaiting_budget_approval` with initial Pareto, baseline,
throughput, memory, and compute estimates. It does not authorize itself to run
generations 1-20 or test.

```bash
# Print plan only; no files or jobs are created.
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli launch \
  --tag faster_rcnn_scratch_20261108_eot0_v2_resolution20

# Create immutable source/config snapshot and start smoke-gated rollout.
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli launch \
  --tag faster_rcnn_scratch_20261108_eot0_v2_resolution20 --submit

# Inspect the existing frozen workflow.
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli status \
  --run fred_runs/faster_rcnn_scratch_20261108_eot0_v2_resolution20
```

Use `resume --run ...` for an interrupted supervisor. `stop --run ...` cancels
this run's jobs and its queued continuation. Explicitly stopped or blocked runs
are not blindly restarted. Use `approve-continuation --run ...` only after
reviewing `reports/initial_review.json`: this explicitly authorizes 20 more
generations, six globally novel successful candidates each, for 128 unique
seed-zero evaluations in total. Three additional seeds are not required for
every evolved architecture; baseline seed variation is reported separately.

## Eight-Hour Allocations

The CPU supervisor pre-arms an `afterany` successor before submitting workers.
It permits at most two concurrent one-H200 training/evaluation allocations.
All jobs are at most eight hours. A signal three minutes before timeout saves
training at the next completed optimizer update. Checkpoints also occur every
200 updates or five minutes and at epoch boundaries. They include the sample
permutation/cursor, optimizer momentum, and Python/NumPy/CPU/CUDA RNG state.

The supervisor adopts existing jobs by unique run/task/attempt identifiers,
resubmits timeouts/preemptions from saved progress, and stops after two
allocations without progress or more than three infrastructure retries.
Numerical/model failures do not receive valid fitness. LLM proposals are
recorded with raw responses/rejections; repeated or failed configurations cannot
consume new candidate slots. No random-search fallback is used.

Later working-tree changes do not change the executable snapshot. Recorded
dependency versions and external data-marker hashes must still match. JSON
records are compared structurally, not by whitespace. Environments are reused,
so do not upgrade their packages while the run is active.

## Approved Finalization

After generation 20, freeze every all-archive three-objective Pareto candidate,
including resolution, and add stock controls at the finalist resolutions.
Fresh final training uses all 172 official-training sequences at frame step 5
for 20 epochs, then official testing covers all 59 test sequences at every
frame. Test predictions resume per sequence and only held-out reports are
written. V2 performs no interim official-test evaluations. Historical interim
test exposure is recorded in the experiment protocol and cannot supply fitness.

Resolution changes compute without changing parameter count. Runtime and peak
memory are reported, but are not additional Pareto objectives. All three AP /
parameter objectives remain unchanged. Twenty epochs is the chosen budget,
not a guarantee of convergence or paper reproduction.


## Per-epoch training/validation loss and mAP logging

Pull the latest `faster-r-cnn-implementation` branch. The implementation is here
in `phase2/faster_rcnn_scratch/v2`, not the legacy seed training script:

- `loss_epochs.py`: fixed-budget epoch orchestration, sample-weighted training
  and validation checkpoint losses, component logs, CSV/JSON and loss/AP plots.
- `monitoring.py`: per-epoch AP evaluation and optional validation-patience mode.
- `worker.py`: connects the logger to resumable training and official testing.
- `cli.py` / `final_only.py`: freeze the explicit logging/seeds/data recipe.

For a fresh fixed-budget batch (after verifying data/environment/GPU readiness):

```bash
.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli launch \
  --tag faster_rcnn_scratch_YYYYMMDD_eot0_v2_unique_logger_run \
  --final-from /absolute/path/to/stopped/generation8/search \
  --final-model g05_slot4_p01 --selection-generation 8 \
  --final-epochs 50 --final-seeds 5 6 --training-subset 152 \
  --epoch-losses --submit
```

Replace YYYYMMDD and use a fresh tag; omit `--submit` for a preview. P6 uses
`--final-model g05_slot0_p01`. `--epoch-losses` records both loss and mAP each
completed epoch. Do not add `--validation-patience` for fixed-budget training.
Data: 152 official challenging-training sequences at step 5, fixed 20 held-out
sequences at step 10, width 1280. Official testing happens after the final epoch.
Each task writes `loss_curves.png/json/csv` and `learning_curves.png/json`.
Losses are evaluated on complete sampled partitions at the same fixed checkpoint,
with gradients disabled and model/RNG state preserved. They are not last-batch
training loss. Individual RPN/RoI loss components are retained in JSON.

The source run, verified dataset exports, CUDA/MMDetection environments and
Matplotlib are still prerequisites; Git does not contain those runtime artifacts.
Pulling source updates does not change already frozen runs or retroactively add
missing historical loss values. Existing runs need a validated migration rather
than edits to their frozen protocols/checkpoint identities.

## Team setup and fresh fixed-50 seed runs

If you are running this for a teammate, confirm their task number and use
their own checkout and FRED paths. Run the preview first and report the model,
seeds, and any missing inputs. Submit only the assigned task after the budget
and shared GPU capacity are approved. A successful preview verifies inputs.
The Slurm smoke result is recorded separately after submission.

### Choose the assignment

| Task | Run-tag owner | Model | Seeds |
| --- | --- | --- | --- |
| 3 | `michelle_a` | P4 (`g05_slot4_p01`) | 5, 6 |
| 4 | `ansh` | P6 (`g05_slot0_p01`) | 1, 2 |
| 5 | `michelle_b` | P6 (`g05_slot0_p01`) | 3, 4 |
| 6 | `richard` | P6 (`g05_slot0_p01`) | 5, 6 |

Tasks 1–2 resume existing training state and require their checkpoint handoff.

### Check the environments and data

Run the commands below from `sota/FRED_LLM_GE` in your own clone of
`richard-p6-seeds-5-6`. Check existing environments first.

```bash
bash ../../scripts/faster_rcnn/setup_team_v2.sh --check-only
```

If the environments are missing, check your available storage quota and run
`bash ../../scripts/faster_rcnn/setup_team_v2.sh` to install them. An existing
environment that fails verification needs its specific error diagnosed.

The controller environment uses the repository-root `pyproject.toml` and
`uv.lock`; the detector environment uses the Faster R-CNN `requirements.lock`
and builds the CUDA 12.1.1 MMCV ops for H200 (`sm_90`). Existing environments
are checked rather than silently replaced. The launch workflow expects these at
the repository root as `.venv` and `.venv-faster-rcnn`.
For this scratch workflow, setup skips downloading the separate COCO checkpoint;
each seed and the architecture smoke test use random initialization.

Reuse your existing FRED cache. Set `FRED_DATA_ROOT` to the directory containing
`splits/` and `final_train_step5/` when it lives outside the default repository
cache. The launcher uses a complete `search_val_step10/` export if available.
Otherwise, it reads every other frame of the same 20 held-out sequences in
`final_train_step5/`, which gives the step-10 sample without writing a second
copy. Those 20 sequences are excluded from SGD. If you have the original FRED ZIPs, set
`FRED_ARCHIVE_ROOT` to their parent directory so `final_eval.py` reads held-out
frames and annotations from your `train/<id>.zip` and `test/<id>.zip`. With no ZIP
path, held-out evaluation uses its existing temporary-download path. Preview
checks the existing export files and submits nothing. Setup and preview do
not build FRED exports. Setup installs several gigabytes of packages, so use
a clone with enough space under your storage quota.

The launcher uses the generation-8 architecture sources and manifest tracked
in Git for P4 and P6. Each seed starts with random weights. Fresh Tasks 3–6
need no access to another teammate's PACE storage.

### Preview and submit

Set `TASK` and `OWNER` from the same row in the assignment table. The commands
below use Task 6 as the example.

```bash
# Set these only if using storage paths outside the defaults.
# export FRED_DATA_ROOT=/path/to/existing/challenging-cache
# export FRED_ARCHIVE_ROOT=/path/to/existing/fred-zips
TASK=6
OWNER=richard
RUN_TAG="faster_rcnn_scratch_$(date +%Y%m%d)_eot0_v2_${OWNER}_task${TASK}_$(date +%H%M%S)"

# Verifies the published selection and existing FRED data.
bash ../../scripts/faster_rcnn/launch_team_v2.sh "$TASK" "$RUN_TAG" --preview

# Only after coordinator approval of the budget and shared GPU capacity:
bash ../../scripts/faster_rcnn/launch_team_v2.sh "$TASK" "$RUN_TAG" --submit
```

### Assign additional seeds

A new teammate can use the same setup and existing FRED data for an approved
seed batch. Agree on unused seed IDs in 1–30 for the chosen model before
launching. The numbered launcher stays tied to the assignments above. For
additional seeds, use the same fixed-50 profile directly. For example, to
preview P6 seeds 7 and 8 from `sota/FRED_LLM_GE`:

```bash
RUN_TAG="faster_rcnn_scratch_$(date +%Y%m%d)_eot0_v2_p6_s07_s08_$(date +%H%M%S)"
FRED_ARGS=()
if [[ -n "${FRED_DATA_ROOT:-}" ]]; then
  FRED_ARGS+=(--fred-data-root "$FRED_DATA_ROOT")
fi
if [[ -n "${FRED_ARCHIVE_ROOT:-}" ]]; then
  FRED_ARGS+=(--fred-archive-root "$FRED_ARCHIVE_ROOT")
fi
PYTHONPATH=../.. ../../.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli \
  launch --tag "$RUN_TAG" --published-fixed50 --selection-generation 8 \
  --final-model g05_slot0_p01 --final-seeds 7 8 --final-epochs 50 \
  --training-subset 152 --epoch-losses "${FRED_ARGS[@]}"
```

Use `g05_slot4_p01` for P4. Once the environment check and preview pass and
the batch is approved, repeat the command with `--submit`.

### Monitor and collect results

After submission, monitor the frozen run from `sota/FRED_LLM_GE`:

```bash
squeue -u "$USER"
PYTHONPATH=../.. ../../.venv/bin/python -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli \
  status --run "../../fred_runs/$RUN_TAG"
```

Check `tasks/smoke/result.json` for `"status": "complete"`. The supervisor
schedules the seeds after accepting that result. If the run reports `blocked`,
inspect `status.json` for the reason and check `logs/` for the relevant Slurm
output before retrying.

Each seed directory (`tasks/final_000_s05/` and `tasks/final_000_s06/` for
Task 6) contains the loss and mAP curves. It also contains the rolling
`training.pt` checkpoint with model, optimizer, RNG, and batch position. Training
updates it at initialization, every 200 steps or five minutes, at epoch
boundaries, and on Slurm's shutdown signal. `model.pt` holds the completed
epoch-50 weights used for official held-out evaluation.

After both seeds finish, collect `reports/final_seed_samples.csv` and
`manifest.json` for the cross-run analysis. The CSV contains one held-out
result per seed for comparison with the baseline.

The launcher uses the existing V2 CLI, which freezes code, protocol, data-marker
hashes, and package versions in each run manifest. It requests one H200 GPU per
worker and runs at most two workers for that run. It does not enforce a global
GPU limit across users or independent runs. A final-only run now performs a
GPU smoke task on the exact selected architecture—including loss/backward,
checkpoint round-trip, prediction, and parameter-count checks—before scheduling
the seed workers.

These are the handoff's fixed-50 runs: each epoch logs evaluation-mode loss
totals/components on the complete fixed training and validation partitions and
training/validation mAP50 and mAP50:95. The final epoch is selected; there is no
patience or early stopping. The separate PDF proposal for a matched-size clean
training subset and validation-mAP early stopping is a different protocol and
must not be mixed into these comparisons.

The longer-term Welch analysis is a separate, 30-seed cohort per model being
compared. These Task 3–6 runs contribute only their assigned seed pairs; their
two-seed summaries are not a 30-seed result or a significance test. Preserve
each seed's final-evaluation metrics together with its frozen run manifest, and
only combine runs that match in model identity, training/validation/test
partitions, initialization and epoch budget, evaluation protocol, and requested
GPU class (currently H200). Do not combine these fixed-50 runs with the distinct
`procedure1280` final-only protocol.

Run the Python checks from `sota/FRED_LLM_GE` with the team controller:

```bash
PYTHONPATH=../.. ../../.venv/bin/python -m pytest -q phase2/faster_rcnn_scratch/v2
```
