# Checkpoints

Weights are not bundled in this first publication copy, and no public download
location has been assigned. We do not provide invented URLs. Until weights are
published separately, independent users must train the listed configurations
or obtain the exact weights from the authors.

`configs/formal_runs.json` lists all 30 final weight paths and SHA-256 hashes.
Place supplied weights at those relative paths under `checkpoints/`.
Directory names are standardized publication labels; checkpoint SHA-256 hashes
are unchanged and identify the same archived weights. Training via
`scripts/run_training.py` uses these paths, but bitwise training reproduction across
different software/hardware versions is not promised.

The latency benchmark additionally expects the two CIFAR-100 Seed 0 NS K=1
`checkpoint.pth` files in the same directories as their final weights. It checks
their stored zero-based epoch is 99 and uses their `model_state_dict` for both
Standard and NS. These files are also not bundled.

Freshly trained weights will generally have different hashes; existing hashes
identify the exact archived results, not a pass/fail accuracy threshold.
