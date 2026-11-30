# Selected evolved model: g05_slot4_p01

- `source.py`: architecture definition (28,957,013 parameters; width 1280).
- `model.pt`: completed 20-epoch evolution-search checkpoint, seed 0.
- `resolved.json`: resolved architecture and initialization identity.
- `result.json`: search-validation results, not official-test performance.
- `provenance.json`: original location and verified SHA-256 file hashes.

This is the historical search checkpoint, not seed 1’s final-training checkpoint.
For the independent seeds 5–10 experiment, reuse the architecture but initialize
fresh random weights; do not load this checkpoint.

GitHub public forks reject new LFS objects. The checkpoint is therefore stored
as `model.pt.part01` and `model.pt.part02`, each below the normal file-size limit.
After cloning, run `python restore_checkpoint.py` in this directory to reconstruct
`model.pt`; the script verifies its original SHA-256 before publishing the file.
