"""Read legacy or annotation-based Standard without changing source values."""
import json
import numpy as np
import pandas as pd

from derivative_formula_recompute import read_table


def resolve_waveform_source(release, version, stage=None):
    """Resolve only accepted registered releases or the frozen legacy QC view."""
    if version.get('stage_layout') == 'excel_source_processed_registry_v1':
        if stage not in {'registry', 'standard'}:
            raise ValueError('Registered Standard requires explicit registry stage')
        relative = 'registry/registry.h5'
        if (version.get('registry', {}).get('payload') != relative
                or version.get('registry', {}).get('byte_identical_to_processed') is not True
                or version.get('acceptance', {}).get('registry_registration_passed') is not True):
            raise ValueError('Standard registry acceptance missing')
    else:
        if stage not in {None, 'qc'}:
            raise ValueError('Legacy waveform exporter requires the frozen QC stage')
        relative = 'processed/processed_institutes_qc_gated.h5'
    return release / relative


def read_endpoint_annotations(group, policy=None):
    available = [name for name in ('annotations', 'targets') if name in group]
    if len(available) != 1:
        raise ValueError('Ambiguous or missing annotation/target sections')
    frame = read_table(group[available[0]], 'raw')
    if not policy or not any(policy.values()) or 'annotation_flags' not in group:
        return frame
    flags = group['annotation_flags']
    ids = flags['examination_ids'].asstr()[:]
    if not np.array_equal(ids, frame.Examination_ID.astype(str).to_numpy()):
        raise ValueError('Annotation flag identity alignment differs from annotations')
    result = frame.copy()
    for name, enabled in policy.items():
        if not enabled:
            continue
        node = flags[name]
        fields = json.loads(node.attrs.get('columns_json', 'null'))
        if (not isinstance(fields, list) or not set(fields).issubset(frame.columns)
                or node.dtype != np.dtype(bool) or node.shape != (len(frame), len(fields))
                or node.attrs.get('feature_rows', len(frame)) != len(frame)):
            raise ValueError('Annotation flag row/column alignment differs from annotations')
        mask = node[:]
        if name == 'missing_flag' and not np.array_equal(mask, frame[fields].isna().to_numpy()):
            raise ValueError('Annotation missing_flag disagrees with values')
        for i, field in enumerate(fields):
            result.loc[mask[:, i], field] = np.nan
    return result


def read_waveform_features(group, policy):
    frame = read_table(group, 'features')
    if policy is None or not any(policy.values()):
        return frame
    fields = [n for n in frame if n != 'Examination_ID']
    values = frame[fields].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values)
    for name, enabled in policy.items():
        if not enabled:
            continue
        node = group[name]
        if (node.dtype != np.dtype(bool) or node.shape != values.shape
                or json.loads(node.attrs.get('columns_json', 'null')) != fields
                or node.attrs.get('feature_rows', len(frame)) != len(frame)):
            raise ValueError(f'Standard {name} row/column alignment differs from features')
        mask = node[:]
        if name == 'missing_flag' and not np.array_equal(mask, frame[fields].isna().to_numpy()):
            raise ValueError('Standard missing_flag disagrees with values')
        valid &= ~mask
    if 'Time' in fields and not valid[:, fields.index('Time')].all():
        raise ValueError('Invalid structural time cannot be replaced or masked for splitting')
    result = frame.copy()
    for index, field in enumerate(fields):
        result[field] = np.where(valid[:, index], values[:, index], np.nan)
    return result
