"""Independently recompute saved-route metrics; not a substitute for study gates."""
from pathlib import Path
import json

import numpy as np
import torch

from .fixed_evaluation import evaluate_generated_outputs
from .numerical_audit import audit_generated
from .utils import file_sha256


def verify_required_routes(directory, stats, requirements):
    """Reject missing/extra routes, wrong denominators and fictitious cycle zeros.

    The production caller supplies all routes and cohort counts from the frozen
    study contract. This helper never infers the required scope from artifacts
    that happen to exist, or treats a subset as a completed fit.
    """
    root = Path(directory).resolve()
    if not requirements:
        raise ValueError('No explicit evaluation requirements')
    expected_predictions, reports, not_applicable = set(), {}, []
    for relative, required in requirements.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Required route escaped the evaluation root')
        if required['kind'] == 'query_only_cycle_not_applicable':
            metadata = path / 'CYCLE_EVALUATED.json'
            if not metadata.exists():
                raise ValueError(f'Required not-applicable cycle missing: {relative}')
            report = json.loads(metadata.read_text())
            if (report.get('status') != 'not_applicable' or report.get('metrics', 'absent') is not None
                    or report.get('reason') != 'query-only has no source recovery interpretation'
                    or (path / 'predictions.npz').exists()):
                raise ValueError('Query-only cycle must be explicit N/A, not a zero-valued metric')
            not_applicable.append(relative)
            continue
        if not (path / 'predictions.npz').exists():
            raise ValueError(f'Required prediction route missing: {relative}')
        report = verify_saved_route(path, stats)
        if report['records'] != required['records']:
            raise ValueError(f'Required route membership count differs: {relative}')
        if required['kind'] == 'observed_source_cycle':
            metadata = json.loads((path / 'CYCLE_EVALUATED.json').read_text())
        else:
            metadata = json.loads((path / 'metrics.json').read_text())
            if metadata['target_kind'] != required['kind']:
                raise ValueError('Required target interpretation differs')
        expected_predictions.add(path / 'predictions.npz')
        reports[relative] = report
    actual = {p.resolve() for p in root.rglob('predictions.npz')}
    if actual != expected_predictions:
        raise ValueError('Unexpected or missing prediction routes in the fit contract')
    return {'numerical_routes_verified': len(reports), 'routes': reports,
        'not_applicable_cycles': not_applicable, 'task_accepted': False,
        'contract_scope_provided_before_inspecting_available_predictions': True}


def _compare(actual, recorded, location='metric'):
    if isinstance(actual, dict):
        if not isinstance(recorded, dict) or actual.keys() != recorded.keys():
            raise ValueError(f'{location} fields differ')
        for key, value in actual.items():
            _compare(value, recorded[key], f'{location}.{key}')
    elif isinstance(actual, list):
        if not isinstance(recorded, list) or len(actual) != len(recorded):
            raise ValueError(f'{location} length differs')
        for index, value in enumerate(actual):
            _compare(value, recorded[index], f'{location}[{index}]')
    elif isinstance(actual, float):
        if not isinstance(recorded, (int, float)) or not np.isclose(actual, recorded, rtol=1.e-10, atol=1.e-12):
            raise ValueError(f'{location} differs from saved predictions')
    elif actual != recorded:
        raise ValueError(f'{location} differs from saved predictions')


def verify_saved_route(directory, stats):
    """Verify all four outputs and mean without hiding unobserved violations.

    This gate accepts only the route's numerical evidence. Data, checkpoint,
    forward/cycle lineage, clinical and preservation gates remain mandatory
    at task/study level and are deliberately not implied by this return value.
    """
    root = Path(directory)
    metadata_path = root / 'metrics.json'
    cycle = not metadata_path.exists()
    if cycle:
        metadata_path = root / 'CYCLE_EVALUATED.json'
    metadata = json.loads(metadata_path.read_text())
    expected = metadata['prediction_sha256'] if cycle else metadata['files']['predictions.npz']
    if file_sha256(root / 'predictions.npz') != expected:
        raise ValueError('Saved prediction binding differs')
    if metadata['draws'] != 4 or metadata['ode_steps'] != 16:
        raise ValueError('Fixed evaluation draw/step protocol differs')
    with np.load(root / 'predictions.npz', allow_pickle=False) as saved:
        samples, prediction = saved['samples'], saved['prediction']
        target, observed = saved['target'], saved['observed_mask']
        sequence, phase, keys = saved['sequence_mask'], saved['phase'], saved['query_keys']
        if (samples.shape != (4, *prediction.shape) or prediction.shape != target.shape
                or observed.shape != target.shape or sequence.shape != target.shape[:2]
                or phase.shape != sequence.shape or len(keys) != len(prediction)
                or len(set(keys.tolist())) != len(keys)
                or observed.dtype != np.bool_ or sequence.dtype != np.bool_):
            raise ValueError('Saved route shape, membership or mask differs')
        if not np.array_equal(samples.astype(np.float64).mean(0)[sequence], prediction[sequence]):
            raise ValueError('Saved mean prediction differs from its four draws')
        if not cycle:
            if file_sha256(root / 'frozen_query.pt') != metadata['files']['frozen_query.pt']:
                raise ValueError('Frozen query binding differs')
            frozen = torch.load(root / 'frozen_query.pt', map_location='cpu', weights_only=False)
            if keys.tolist() != frozen['keys']:
                raise ValueError('Frozen route membership differs')
            for key, values in (('y', target), ('y_mask', observed), ('seq_mask', sequence), ('phase', phase)):
                if not np.array_equal(values, frozen['query'][key].cpu().numpy(), equal_nan=True):
                    raise ValueError(f'Frozen query {key} differs from saved output')
            if tuple(frozen['noise'].shape) != samples.shape:
                raise ValueError('Frozen common-noise shape differs')
        elif file_sha256(root / 'reverse_noise.pt') != metadata['reverse_noise_sha256']:
            raise ValueError('Reverse noise binding differs')
        recomputed = evaluate_generated_outputs(prediction, target, observed, sequence, stats)
        _compare(recomputed, metadata['metrics'])
        if len(metadata['draw_audits']) != 4:
            raise ValueError('Missing per-draw numerical audit')
        for draw, recorded in zip(samples, metadata['draw_audits'], strict=True):
            current = audit_generated(torch.from_numpy(draw), torch.from_numpy(sequence), stats,
                torch.from_numpy(observed), provenance=recorded['provenance'])
            _compare(current, recorded, 'draw metric')
    return {'route': metadata['route'], 'records': len(keys), 'verified_draws': 4,
        'prediction_sha256': expected, 'report_sha256': file_sha256(metadata_path),
        'route_numerical_evidence_verified': True, 'task_accepted': False,
        'finite_impossible_values_are_diagnostic_not_exclusions': True}
