# Saved aggregate verification

Run `python verify_aggregate_release.py --root .` with Python 3.10 or later.
The standard-library check validates per-seed values, means and sample SDs, the ten trained core-table rows including normalized gas anchor MAE, deterministic anchor metadata, ODE selection-rule reversal, all 289 transport updates and file hashes. The cost table is hash-bound. This verifies saved results, not training, inference or clinical accuracy. Current Chinese table numbering is provided by the outer submission index.
