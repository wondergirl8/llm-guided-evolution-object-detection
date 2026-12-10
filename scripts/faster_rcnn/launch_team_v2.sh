#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/faster_rcnn/launch_team_v2.sh TASK RUN_TAG [--preview|--submit]" >&2
    echo "Fresh fixed-50 assignments: TASK 3, 4, 5, or 6 from the team handoff." >&2
    exit 2
}

[[ $# -ge 2 && $# -le 3 ]] || usage

TASK="$1"
RUN_TAG="$2"
ACTION="${3:---preview}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

case "$TASK" in
    3) OWNER=michelle_a; MODEL=g05_slot4_p01; SEED_A=5; SEED_B=6 ;;
    4) OWNER=ansh; MODEL=g05_slot0_p01; SEED_A=1; SEED_B=2 ;;
    5) OWNER=michelle_b; MODEL=g05_slot0_p01; SEED_A=3; SEED_B=4 ;;
    6) OWNER=richard; MODEL=g05_slot0_p01; SEED_A=5; SEED_B=6 ;;
    *) echo "Only fresh-seed tasks 3-6 are supported; tasks 1-2 require the handoff's migration/transfer gates." >&2; exit 2 ;;
esac

if [[ "$ACTION" != "--preview" && "$ACTION" != "--submit" ]]; then
    usage
fi
for command in sbatch squeue sacct; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "Required Slurm command is unavailable: $command" >&2
        exit 1
    fi
done
if ! type module >/dev/null 2>&1; then
    echo "The site's module command is unavailable; the H200 worker environment cannot be loaded." >&2
    exit 1
fi
if [[ ! "$RUN_TAG" =~ ^faster_rcnn_scratch_[0-9]{8}_eot0_v2_[a-z0-9_-]+$ ]]; then
    echo "RUN_TAG must match faster_rcnn_scratch_YYYYMMDD_eot0_v2_<unique-lowercase-name>." >&2
    exit 1
fi
if [[ "$RUN_TAG" != *"_${OWNER}_"* ]]; then
    echo "RUN_TAG must include the assigned owner name: $OWNER" >&2
    exit 1
fi
if [[ -e "$TASK_ROOT/fred_runs/$RUN_TAG" ]]; then
    echo "Run directory already exists; choose a fresh RUN_TAG." >&2
    exit 1
fi

echo "Task $TASK: $OWNER / $MODEL / seeds $SEED_A,$SEED_B / 50 fixed epochs"
echo "Selection: final epoch only; early stopping and validation patience disabled."
echo "Slurm worker allocations are H200-constrained; coordinate shared GPU capacity before submission."
echo "Run directory: $TASK_ROOT/fred_runs/$RUN_TAG"

COMMAND=(
    "$TASK_ROOT/.venv/bin/python"
    -m sota.FRED_LLM_GE.phase2.faster_rcnn_scratch.v2.cli
    launch
    --tag "$RUN_TAG"
    --published-fixed50
    --final-model "$MODEL"
    --selection-generation 8
    --final-epochs 50
    --final-seeds "$SEED_A" "$SEED_B"
    --training-subset 152
    --epoch-losses
)
if [[ -n "${FRED_DATA_ROOT:-}" ]]; then
    COMMAND+=(--fred-data-root "$FRED_DATA_ROOT")
fi
if [[ -n "${FRED_ARCHIVE_ROOT:-}" ]]; then
    COMMAND+=(--fred-archive-root "$FRED_ARCHIVE_ROOT")
fi
if [[ "$ACTION" == "--submit" ]]; then
    bash "$SCRIPT_DIR/setup_team_v2.sh" --check-only
    COMMAND+=(--submit)
fi
PYTHONPATH="$TASK_ROOT${PYTHONPATH:+:$PYTHONPATH}" "${COMMAND[@]}"
