#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TASK_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
cd "$TASK_ROOT"

case "${1:-}" in
    '') MODE=setup ;;
    --check-only) MODE=check ;;
    *) MODE=invalid ;;
esac
if [[ $# -gt 1 || "$MODE" == invalid ]]; then
    echo "Usage: bash scripts/faster_rcnn/setup_team_v2.sh [--check-only]" >&2
    exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required; install it using the site's approved method." >&2
    exit 1
fi

if [[ -x .venv/bin/python ]]; then
    uv sync --locked --check --python 3.12
elif [[ "$MODE" == "check" ]]; then
    echo "The repo-root controller environment is missing; run setup_team_v2.sh first." >&2
    exit 1
else
    uv sync --locked --python 3.12
fi

if [[ -x .venv-faster-rcnn/bin/python ]]; then
    echo "Using the existing detector environment without modifying it."
elif [[ -e .venv-faster-rcnn || -L .venv-faster-rcnn ]]; then
    echo "The detector environment path exists but has no usable Python; inspect it before setup." >&2
    exit 1
elif [[ "$MODE" == "check" ]]; then
    echo "The detector environment is missing; run setup_team_v2.sh first." >&2
    exit 1
else
    bash scripts/faster_rcnn/setup.sh --skip-checkpoint
fi

uv pip check --python .venv-faster-rcnn/bin/python
.venv-faster-rcnn/bin/python - sota/FRED_LLM_GE/phase1_detection/seeds/faster_rcnn/requirements.lock <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import unquote, urlparse

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename
from packaging.version import Version

lock = Path(sys.argv[1])
errors = []
for raw in lock.read_text().splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    requirement = Requirement(line)
    try:
        installed = Version(version(requirement.name))
    except PackageNotFoundError:
        errors.append(f"{requirement.name}: not installed")
        continue
    if requirement.url:
        wheel = Path(unquote(urlparse(requirement.url).path)).name
        expected = parse_wheel_filename(wheel)[1]
        matches = installed == expected
    else:
        matches = requirement.specifier.contains(installed, prereleases=True)
    if not matches:
        errors.append(f"{requirement.name}: installed {installed}, lock requires {line}")

if errors:
    raise SystemExit("Detector environment does not match requirements.lock:\n  " + "\n  ".join(errors))
PY

.venv-faster-rcnn/bin/python - <<'PY'
import torch
import mmcv
import mmdet
from mmcv.ops import nms, roi_align

print("detector:", {
    "python_torch": torch.__version__,
    "mmcv": mmcv.__version__,
    "mmdet": mmdet.__version__,
    "cuda_available_on_this_node": torch.cuda.is_available(),
    "ops": bool(nms and roi_align),
})
PY

echo "Controller environment is lock-checked; detector environment matches requirements.lock."
echo "The P6 GPU smoke test runs in the first Slurm allocation before seed training."
