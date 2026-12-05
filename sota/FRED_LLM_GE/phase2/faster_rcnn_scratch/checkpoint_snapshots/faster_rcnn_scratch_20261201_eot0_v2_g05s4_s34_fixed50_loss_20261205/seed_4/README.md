# seed_4

Resumable SGD snapshot with optimizer/order/RNG; not final epoch-50 weights.

Original directory: `/storage/ice1/3/8/mgrushina3/llm-guided-evolution-object-detection/fred_runs/faster_rcnn_scratch_20261201_eot0_v2_g05s4_s34_fixed50_loss/tasks/final_000_s04`.

Run `python restore_checkpoint.py` in this directory after downloading all parts.
It reconstructs `training.pt` and verifies the SHA-256 stored in provenance.json.
The checkpoint is split below GitHub's file-size limit because LFS uploads to
this public fork were rejected. Do not use a resumable snapshot as a completed
50-epoch result. Data and virtual environments are not included; exact training
resume also requires the source run's matching frozen code and dataset exports.

Snapshot epoch field: 19; next sample position: 0.
The epoch field counts completed training epochs; scoring may still be pending.
Architecture source: source.py. Protocol and manifest accompany SGD snapshots.
For fresh independent-seed experiments, use the architecture and random weights,
not these trained checkpoints.
