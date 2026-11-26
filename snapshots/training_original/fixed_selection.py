"""Pre-fit fixed internal queries, anchors and per-examination evaluation RNG.

No current transport plan, external records or optimizer seed enters selection.
The cache is private and content-bound. Runtime batching cannot change its
evaluation groups (16 cases), noise, or member/query order.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from .data import CPETTensorDataset
from .config import ExperimentConfig
from .model import VirtualStandardCPET
from .utils import atomic_json, file_sha256
from .numerical_audit import audit_generated, require_finite
from .losses import masked_flow_loss, pairwise_dependence_loss, stochastic_diversity_loss
from .objectives import ode_reconstruction


NAMESPACE = "virtual_fixed_selection_v1"
EVALUATION_GROUP_SIZE = 16


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _key(records, index: int) -> str:
    return f"{records.centers[int(records.center[index])]}::{records.exam_ids[index]}"


def _fingerprint(dataset: CPETTensorDataset) -> str:
    records = dataset.records
    digest = hashlib.sha256(json.dumps(dataset.stats.__dict__, sort_keys=True).encode())
    order = sorted(range(len(records)), key=lambda i: _key(records,i))
    for index in order:
        digest.update(_key(records,index).encode())
        for values in (dataset.y, dataset.load, dataset.static, records.y_mask, records.seq_mask,
                       records.phase, records.device, records.time_seconds):
            if values is not None:
                item = np.ascontiguousarray(values[index])
                digest.update(str(item.dtype).encode())
                digest.update(str(item.shape).encode())
                digest.update(item.tobytes())
    return digest.hexdigest()


def _choose(records, indices: np.ndarray, maximum: int) -> list[int]:
    count = min(maximum,len(indices))
    centers = sorted(set(int(records.center[i]) for i in indices))
    if count < len(centers):
        raise ValueError("Selection quota cannot include every participating centre")
    pools = {c: sorted((int(i) for i in indices if records.center[i] == c),
                      key=lambda i: (_digest(NAMESPACE+'::'+_key(records,i)), _key(records,i))) for c in centers}
    quota = {c: 1 for c in centers}
    remaining = count - len(centers)
    while remaining:
        eligible = [c for c in centers if quota[c] < len(pools[c])]
        weight = sum(len(pools[c]) for c in eligible)
        exact = {c: remaining*len(pools[c])/weight for c in eligible}
        allocation = {c:min(int(exact[c]),len(pools[c])-quota[c]) for c in eligible}
        for c in eligible:
            quota[c] += allocation[c]
            remaining -= allocation[c]
        if remaining:
            for c in sorted(eligible,key=lambda c: (-(exact[c]-int(exact[c])),records.centers[c])):
                if quota[c] < len(pools[c]):
                    quota[c] += 1
                    remaining -= 1
                    if not remaining:
                        break
    selected = [i for c in centers for i in pools[c][:quota[c]]]
    return sorted(selected,key=lambda i: (_digest(NAMESPACE+'::'+_key(records,i)),_key(records,i)))


def _batch(dataset, indices):
    return default_collate([dataset[int(i)] for i in indices])


def _noise(keys: list[str], route: str, shape: tuple[int,int]) -> torch.Tensor:
    return torch.stack([torch.stack([
        torch.randn(shape,generator=torch.Generator().manual_seed(
            int(_digest(f"{NAMESPACE}::{key}::{route}::{draw}")[:15],16)))
        for key in keys]) for draw in range(4)])


def prepare_selection(dataset: CPETTensorDataset, cfg: ExperimentConfig, output: str | Path) -> dict:
    root = Path(output)
    root.mkdir(parents=True,exist_ok=True)
    if (root / "selection.json").exists() or (root / "queries_anchors_rng.pt").exists():
        raise FileExistsError("Fixed selection must not overwrite an existing cache")
    records = dataset.records
    keys = [_key(records,i) for i in range(len(records))]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate centre-scoped examination key")
    source = _choose(records,records.source_indices(),cfg.training.fullcurve_selection_records)
    reference = _choose(records,records.reference_indices(),cfg.training.fullcurve_selection_records)
    if not source or not reference:
        raise ValueError("Fixed selection requires both internal source and reference validation pools")
    ref_all = sorted(records.reference_indices().tolist(),key=lambda i: keys[i])
    query_indices = [ref_all[int(_digest(NAMESPACE+'::reference_query::'+keys[i])[:15],16)%len(ref_all)] for i in source]
    source_batch, query_batch, reference_batch = [_batch(dataset,indices) for indices in (source,query_indices,reference)]
    query_batch["static"] = source_batch["static"].clone()
    query_batch["device"] = torch.zeros_like(query_batch["device"])
    core = [records.channels.index(name) for name in ("VO2","VCO2","VE")]
    for batch,label in ((source_batch,"source"),(reference_batch,"reference")):
        support = batch["y_mask"] & batch["seq_mask"][...,None]
        if not bool(support[...,core].any(0).any(0).all()):
            raise ValueError(f"Fixed {label} list has an entirely unobserved core scoring channel; no replacement")
        if not bool(support[...,core].any(2).any(1).all()):
            raise ValueError(f"Fixed {label} list has a case with no core scoring support; no replacement")
    # Alignment is parameter-free. Do not consume training RNG to instantiate
    # the existing implementation, and do not change its historical algorithm.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        from copy import deepcopy
        model_cfg = deepcopy(cfg.model)
        model_cfg.query_only = False
        model_cfg.source_anchor = model_cfg.anchor_input_enabled = True
        model = VirtualStandardCPET(model_cfg,len(records.channels),4).eval()
        aligned = [model.source_anchor(
            {k:v[start:start+16] for k,v in source_batch.items() if isinstance(v,torch.Tensor)},
            {k:v[start:start+16] for k,v in query_batch.items() if isinstance(v,torch.Tensor)},return_mask=True)
            for start in range(0,len(source),16)]
        anchors=torch.cat([value for value,mask in aligned])
        anchor_mask=torch.cat([mask for value,mask in aligned])
    source_keys,reference_keys = [[keys[i] for i in indices] for indices in (source,reference)]
    noise = _noise(source_keys,"source_forward_reverse",tuple(source_batch["y"].shape[1:]))
    reference_noise = _noise(reference_keys,"reference_self",tuple(reference_batch["y"].shape[1:]))
    cache = {"source":source_batch,"query":query_batch,"reference":reference_batch,
             "source_keys":source_keys,"reference_keys":reference_keys,
             "anchors":anchors,"reference_anchors":reference_batch["y"].clone(),
             "anchor_mask":anchor_mask,"reference_anchor_mask":reference_batch["y_mask"].clone(),
             "noise":noise,"reference_noise":reference_noise,
             "evaluation_group_size":EVALUATION_GROUP_SIZE}
    artifact = root / "queries_anchors_rng.pt"
    torch.save(cache,artifact)
    binding = {"source_keys":source_keys,"reference_keys":reference_keys,
               "query_keys":[keys[i] for i in query_indices],"dataset_sha256":_fingerprint(dataset),
               "namespace":NAMESPACE,"evaluation_group_size":EVALUATION_GROUP_SIZE,
               "draws":4,"ode_steps":16,"anchor_workload_weight":.5,"anchor_temperature":.05,
               "anchor_algorithm_sha256":file_sha256(Path(__file__).with_name("model.py")),
               "reference_anchor_policy":"own_observed_array", "source_anchor_policy":"phase_progress_load_kernel",
               "normalization":dataset.stats.__dict__,"channels":records.channels}
    for name in ("anchors","reference_anchors","anchor_mask","reference_anchor_mask","noise","reference_noise"):
        binding[name+"_sha256"] = hashlib.sha256(cache[name].numpy().tobytes()).hexdigest()
    selection_hash = _digest(json.dumps(binding,sort_keys=True))
    report = {**binding,"selection_sha256":selection_hash,"artifact_sha256":file_sha256(artifact),
              "source_records":len(source),"reference_records":len(reference),
              "transport_used_for_member_or_query_selection":False}
    with (root/"selection_cases.csv").open("x",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["role","order","centre","examination_id","query_centre","query_examination_id"])
        for role,indices,queries in (("source",source,query_indices),("reference",reference,reference)):
            for rank,(i,j) in enumerate(zip(indices,queries)):
                writer.writerow([role,rank,records.centers[int(records.center[i])],records.exam_ids[i],
                                 records.centers[int(records.center[j])],records.exam_ids[j]])
    atomic_json(root/"selection.json",report)
    return report


def load_selection(output: str | Path, dataset: CPETTensorDataset) -> dict:
    root = Path(output)
    metadata = json.loads((root/"selection.json").read_text())
    artifact = root/"queries_anchors_rng.pt"
    if file_sha256(artifact) != metadata["artifact_sha256"] or _fingerprint(dataset) != metadata["dataset_sha256"]:
        raise ValueError("Fixed selection cache or validation dataset was changed")
    if file_sha256(Path(__file__).with_name("model.py")) != metadata["anchor_algorithm_sha256"]:
        raise ValueError("Anchor implementation changed after selection freeze")
    cache = torch.load(artifact,map_location="cpu",weights_only=True)
    lookup = {_key(dataset.records,i):i for i in range(len(dataset))}
    cache["source_indices"] = np.asarray([lookup[k] for k in cache["source_keys"]])
    cache["reference_indices"] = np.asarray([lookup[k] for k in cache["reference_keys"]])
    cache["metadata"] = metadata
    return cache


def _slice(batch: dict, start: int, stop: int, device: torch.device) -> dict:
    return {k:(v[start:stop].to(device) if isinstance(v,torch.Tensor) else v[start:stop])
            for k,v in batch.items()}


@torch.no_grad()
def evaluate_selection(model, cache: dict, device: torch.device, cfg: ExperimentConfig, stats) -> dict:
    """Fixed native reference loss plus applicable original auxiliary terms.

Reference reduction is mean of group-masked MSE (fixed groups of 64), then
mean across 4 draws. Source auxiliary losses retain fixed groups of 16 and
their original reductions. No transport endpoint/member selection is used.
    """
    from copy import deepcopy
    if cfg.training.fullcurve_selection_steps != 16 or cfg.evaluation.ode_steps != 16:
        raise ValueError("Fixed full-curve selection and final evaluation require 16 RK4 steps")
    model.eval()
    audits, reference_losses, reference_denominators = [],[],[]
    references = cache["reference"]
    for start in range(0,len(references["y"]),64):
        reference = _slice(references,start,start+64,device)
        encoded = model.encode(reference,adversarial_alpha=0.)
        mask = reference["y_mask"] & reference["seq_mask"][...,None]
        if not bool(mask.any()):
            raise ValueError("Empty fixed reference scoring group; cannot replace or score as zero")
        reference_denominators.append(int(mask.sum()))
        losses=[]
        for draw in range(4):
            noise = cache["reference_noise"][draw,start:start+64].to(device)
            anchor = cache["reference_anchors"][start:start+64].to(device) if model.cfg.source_anchor else None
            prediction,target,_,_ = model.flow_matching(encoded["state"],reference,noise=noise,
                tau=torch.full((len(noise),),.5,device=device),anchor=anchor,
                source_device_state=encoded["device_state"])
            require_finite(prediction[reference["seq_mask"]],"fixed reference native output")
            loss=masked_flow_loss(prediction,target,mask)
            require_finite(loss,"fixed reference native loss")
            losses.append(float(loss))
            if model.cfg.generator_mode == "direct_tcn":
                audits.append(audit_generated(prediction,reference["seq_mask"],stats,mask,
                              provenance=f"reference_endpoint_draw_{draw}"))
        reference_losses.append(float(np.mean(losses)))
    totals={"cycle":[],"state":[],"dependence":[],"diversity":[]}
    source_denominators=[]
    local_cfg=deepcopy(cfg.training)
    local_cfg.ode_steps=16;local_cfg.ode_noise_samples=4;local_cfg.ode_checkpoint=False
    group_size=cache["evaluation_group_size"]
    if group_size != EVALUATION_GROUP_SIZE:
        raise ValueError("Fixed dependence grouping was changed")
    for start in range(0,len(cache["source"]["y"]),group_size):
        source=_slice(cache["source"],start,start+group_size,device)
        query=_slice(cache["query"],start,start+group_size,device)
        noise=cache["noise"][:,start:start+group_size].to(device)
        encoded=model.encode(source,adversarial_alpha=0.)
        support=query["y_mask"] & query["seq_mask"][...,None]
        source_denominators.append(int((source["y_mask"] & source["seq_mask"][...,None]).sum()))
        if model.cfg.query_only:
            samples=torch.stack([model.generate(encoded["state"],query,steps=16,noise=draw) for draw in noise])
            for draw,values in enumerate(samples):
                audits.append(audit_generated(values,query["seq_mask"],stats,support,
                                             provenance=f"query_only_forward_draw_{draw}"))
        else:
            anchor=cache["anchors"][start:start+group_size].to(device) if model.cfg.source_anchor and model.cfg.anchor_input_enabled else None
            result=ode_reconstruction(model,encoded["state"],source,query,local_cfg,stats,noise,
                                      source_device_state=encoded["device_state"],fixed_forward_anchor=anchor)
            if result.cycle_loss is None:
                raise ValueError("Fixed source cycle has no denominator; do not report zero")
            samples=result.generated_samples
            totals["cycle"].append(float(result.cycle_loss))
            totals["state"].append(float(result.state_loss))
            totals["dependence"].append(float(pairwise_dependence_loss(encoded["state"],result.standardized_state)))
            audits.extend(result.numerical_audits)
        if not bool(support.any()):
            raise ValueError("No observed support for the fixed diversity objective")
        totals["diversity"].append(float(stochastic_diversity_loss(samples,support,local_cfg.diversity_floor)))
    terms={k:(float(np.mean(v)) if v else None) for k,v in totals.items()}
    reference_only=float(np.mean(reference_losses))
    primary=reference_only + .01*terms["diversity"]
    if not model.cfg.query_only:
        primary += .1*terms["cycle"] + .2*terms["state"] + .1*terms["dependence"]
    if not np.isfinite(primary) or not np.isfinite(reference_only):
        raise FloatingPointError("Nonfinite fixed selection score")
    return {"primary":primary,"reference_only":reference_only,"terms":terms,
            "reference_records":len(references["y"]),"source_records":len(cache["source"]["y"]),
            "reference_group_observed_denominators":reference_denominators,
            "source_group_observed_denominators":source_denominators,
            "reference_group_size":64,"source_group_size":group_size,
            "draws":4,"fullcurve_steps":16,"transport_used_for_selection":False,
            "reference_native_objective":"endpoint_mse" if model.cfg.generator_mode=="direct_tcn" else "flow_mse_tau_half",
            "numerical_audits":audits}
