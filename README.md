# Virtual CPET

Training source for the Virtual CPET Direct and ODE generators. The two configurations in `configs/` specify the recommended full models.

## Training

From the extracted source directory, install the package with Python 3.11 or later and choose one configuration per run.

```bash
python -m pip install .
cpet-train --config configs/direct.yaml --data /path/to/input.h5 --output outputs/direct
cpet-train --config configs/ode.yaml --data /path/to/input.h5 --output outputs/ode
```

Use a new output directory for each fit. CUDA is selected when available. Pass `--device cpu` to use a CPU.

## Input

Supply a preprocessed HDF5 file with groups `splits/train` and `splits/val`. Assign participants to disjoint splits before training. The loader checks examination IDs across splits. Each split must contain examinations from both a source device and the reference device (COSMED by default).

* `features/` contains aligned columns with one row per time point. Include string `Examination_ID`, numeric `Time` in seconds, `Power_Load` in watts, `Load_Phase` (0 rest, 1 exercise, 2 recovery), and the nine channel columns in the chosen YAML.
* `metadata_table/` contains one row per examination with string `Examination_ID`, `Institute_Name`, and `Source_Device`, plus numeric `Gender`, `Age`, `Height_cm`, and `Weight_kg`.
* The loader can use per-feature validity masks in `validity_masks/features/` and grid masks in `validity_masks/grid/`. Its masking and time-grid rules are in `src/virtual_standard_cpet/data.py`.

Normalization is fitted on the training split and applied to validation. Each run writes its validation cache under `selection/` and its logs, fitted normalization, and checkpoints under `fit/`. Keep these outputs with the authorized data. The selected model is saved as `fit/checkpoints/best.pt`.

## License

MIT. Citation metadata is in `CITATION.cff`.
