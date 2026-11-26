# Virtual CPET full source reproduction release

This package accompanies the CMPB manuscript “A framework for generating cardiopulmonary exercise test curves across devices and exercise protocols using unpaired examinations”. It includes the 48 frozen fit configurations and a synthetic-data workflow.

The release is distributed under the [MIT License](LICENSE). Cite version 1.0.0 using its [Zenodo DOI](https://doi.org/10.5281/zenodo.24563690). See [CITATION.cff](CITATION.cff) for citation metadata.

This archive implements the paper's native preprocessing of frozen HDF5 derivatives, training, checkpoint selection, Direct/ODE inference, source-complete forward evaluation, source-return cycles, observed reference self-reconstruction, numerical audits, endpoints, preservation diagnostics, and CSV reporting. It includes 48 frozen fit configurations and the source provenance for the implementation.

The public example uses artificial data. It tests execution and optimizer/checkpoint behavior; it does not reproduce clinical results. Real paper reproduction requires separately authorized HDF5 inputs and, for inference without refitting, a trusted checkpoint.

## Installation

Use a new Python 3.12 environment. Install the CPU dependencies for the artificial example, or a compatible CUDA PyTorch build for paper-sized runs.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python -m pip install --no-deps .
.venv/bin/python verify_release.py
.venv/bin/python -m virtual_cpet_reproduction demo --output /tmp/cpet-demo
```

The demo runs both Direct and ODE. It writes artificial HDF5 files, processes their masks and 10-second grid, estimates normalization from training only, prepares fixed validation queries, executes pretraining, self-flow and joint optimization, saves and selects checkpoints, performs four-draw inference, evaluates forward/cycle/self routes, computes endpoints and preservation diagnostics, and writes `report/metrics.csv`. `DEMO_VERIFICATION.json` explicitly records that it is not a scientific-result reproduction. Outputs are never overwritten.

For GPU execution, install PyTorch for the available CUDA runtime separately, then use `pip install .` and `--device cuda`. `environment-observed.json` records the build host's versions; `environment-training-original.json` preserves the original mixed training environments. Neither promises bitwise equality across CPUs, GPUs, BLAS, PyTorch or CUDA versions.

## Authorized real-data preparation and training

The three inputs must be the frozen preprocessed HDF5 derivatives identified by the SHA256 values in `src/virtual_cpet_reproduction/resources/frozen_inputs.json`. The loader preserves the producer's splits and masks. It neither interpolates missing measurements nor reassigns patients. Checkpoint and query outputs contain clinical derivatives and examination identifiers and must remain access controlled.

```bash
python -m virtual_cpet_reproduction prepare \
  --internal-h5 /authorized/internal.h5 \
  --external-source-h5 /authorized/external_source.h5 \
  --external-reference-h5 /authorized/external_reference.h5 \
  --output /private/cpet-workspace

python -m virtual_cpet_reproduction train \
  --workspace /private/cpet-workspace --run-id A0_direct_20260909 --device cuda

python -m virtual_cpet_reproduction train \
  --workspace /private/cpet-workspace --run-id A0_ode_20260909 --device cuda
```

Preparation recomputes the paper's training-only normalization and checks it against the bundled values with relative tolerance 1e-6 and absolute tolerance 1e-8, recording discrepancies. NumPy percentile/reduction promotion can differ across versions. For the hash-verified paper inputs it then uses the canonical frozen scalers, preserving the original inference coordinates. Data hashes remain exact checks. All 48 task configurations use the original three optimization seeds. A2/query-only and A3/uniform replay must run after the same architecture/seed's A0, whose saved training-side transport they inherit. Other configurations do not need A0. The full epochs, losses, admission policy and internal selection rules are kept. A new fit is a scientific rerun, not an exact continuation of a historical run or a promise to select the identical epoch.

Existing frozen derivatives are the reproducibility boundary of the model experiments. `docs/DATA_SCHEMA.md` documents their required schema. The original upstream derivative producer code is included in `upstream_preprocessing/` with provenance for inspection; raw acquisitions, producer-specific inputs and their authorization are not distributed. Rebuilding those derivatives from raw acquisitions has not been demonstrated by the public artificial example.

## Inference and evaluation

```bash
python -m virtual_cpet_reproduction evaluate \
  --workspace /private/cpet-workspace --run-id A0_direct_20260909 \
  --device cuda --output /private/evaluation/direct-seed1

python -m virtual_cpet_reproduction summarize \
  --evaluation /private/evaluation/direct-seed1 --output /private/report
```

Use `--checkpoint /authorized/best.pt` to evaluate a separately provided trusted checkpoint, or omit it to use the newly trained fit. These checkpoints use PyTorch serialization and must come from a trusted source. `--routes forward cycle self` is the default. `forward` keeps every external source once and assigns an actual reference protocol using input conditions only. Cycle returns the saved forward draws to observed source queries. Self reconstructs observed external reference records with their own observed arrays as anchors, matching the paper's unified observed-self route. None is a paired cross-device patient truth test.

`forward/clinical_endpoints.json` and `forward/preservation.json` reuse the bundled paper functions. Strict numerical violations, tolerance-based flags and missing support remain visible; outputs are not clipped. MMD uses phase-level gas descriptors and training-reference scaling, not all-channel temporal fidelity. Three seeds describe optimizer variation, not independent patients. The per-fit CSV is not a statistical test or the complete publication table layout.

The `aggregate/` directory contains the separately verified published seed metrics and table reconstruction script. Run `python aggregate/verify_aggregate_release.py --root aggregate` for published arithmetic. That step does not train or evaluate a model and is separate from the executable pipeline above.

## Provenance and limits

`SOURCE_PROVENANCE.json` binds source snapshots and configurations. The runnable core uses the frozen evaluation snapshot; `train.py` includes the already accepted query-only ODE activation-checkpoint implementation, which changes memory use while preserving the objective. `fixed_acceptance.py` also includes the current execution-code binding guard, verified by the native tampering test. The original training snapshot and the accepted training execution patch are retained under `snapshots/`. No frozen study source is modified by packaging.

## Historical UOT truncation audit

`audit/uot_results/` provides aggregate dense-mass retention and descriptor-shift diagnostics. They reconstruct saved historical selections from pre-refresh EMA checkpoints; they are not new training experiments or proof of individual clinical matches. Local runs used PyTorch 2.4.1; remote-owned fits used PyTorch 2.12.1. The latter replay holds the recorded solver iteration count and original endpoint indices/order, explicitly separating truncation from stopping-rule and tied-top-k changes. Read both policies before interpreting the validation counts. Authorized access to the original frozen study tree, checkpoints and sparse plans is required to rerun the audit:

```bash
python audit/replay_uot_diagnostics.py --study /authorized/frozen-study \
  --output /private/replay --run-id B0_direct_20260910 --historical-selections
```

This diagnostic does not establish convergence independently when the recorded iteration count is held fixed, and does not replace a coverage-controlled training ablation.

`MANIFEST.json` binds every distributed file. `verify_release.py` rejects missing, changed or unlisted files except Python bytecode/cache and packaging metadata. Private HDF5 files, raw examination IDs, patient arrays, selection caches and fitted model weights are excluded from this source archive. Dataset/checkpoint requests remain subject to custodian authorization.

No new coverage-controlled UOT training ablation or independent generator baseline is part of this release.


## Current submission view (2026-11-08)

Historical comparator rows were moved to the internal archive. The 48 fit configurations and native training/inference source bytes are unchanged. Aggregate verification now includes normalized gas anchor MAE. See CURATION_20261108.json for the data-view changes; this export did not retrain models.

## Release provenance

The accompanying frozen source archive has SHA-256 `d9170b39a03592127d1b333c7d77b0d8f30674e1bcbb5b935c28fc864111b654`. This repository retains all 48 fit configurations and the native model source from that archive. Release preparation removed workstation paths from the provenance and made the historical generalization helper read its workspace and external reference from `VIRTUAL_CPET_ROOT` and `VIRTUAL_CPET_EXTERNAL_REFERENCE`.
