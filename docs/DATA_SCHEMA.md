# Frozen derivative input schema

The executable loader is `virtual_standard_cpet/data.py`. It is the authoritative implementation.

Each HDF5 file contains `splits/<split>/features` and `splits/<split>/metadata_table`. Internal data use `train` and `val`; each external file uses `test`.

The feature group contains row-level `Examination_ID`, `Time` in seconds, `Power_Load`, `Load_Phase` (0 rest, 1 exercise, 2 recovery), and `VO2`, `VCO2`, `VE`, `HR`, `Bf`, `VT`, `PetCO2`, `PetO2`, `SpO2`. The metadata group contains one row per examination with `Examination_ID`, `Institute_Name`, `Source_Device`, `Gender`, `Age`, `Height_cm`, and `Weight_kg`. String datasets use HDF5 strings. Device names use the native mapping in `channels.py`.

`validity_masks/features/<feature>` contains the producer's row-aligned boolean observation masks. When present, these masks define observed support. Optional `validity_masks/grid` retains producer protocol-support provenance, whose accepted field combinations are checked by the loader. Unsupported measurements retain masks and never become observed zero values. A genuine supported zero is distinct from a missing placeholder.

The loader sorts each examination's observed times, aligns to the fixed 10-second grid relative to its origin, retains at most 240 positions for real configurations, and preserves gaps. It does not interpolate. Normalization is fitted only on internal training observations; physical-unit inverse normalization is used for the numerical audit. The synthetic example uses 24 positions solely to exercise this real interface quickly.

Real preparation rejects input hash mismatches rather than accepting a different cohort. Examination-level split checks do not establish patient-level independence. Original cross-partition trace advisories are not re-audited or removed by this package.
