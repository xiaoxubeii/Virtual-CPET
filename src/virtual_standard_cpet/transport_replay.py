"""Content-bound training-only A0 transport history for A2/A3 controls."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .uot import SparseTransportPlan
from .utils import atomic_json, file_sha256


def save_transport(plan: SparseTransportPlan, epoch: int, directory: str | Path,
                   source_keys: list[str], target_keys: list[str]) -> dict:
    root=Path(directory)
    root.mkdir(parents=True,exist_ok=True)
    artifact=root/f"plan_epoch_{epoch:03d}.npz"
    if artifact.exists():
        raise FileExistsError(artifact)
    np.savez_compressed(artifact,target_indices=plan.target_indices,probabilities=plan.probabilities,
        row_mass=plan.row_mass,effective_neighbors=plan.effective_neighbors,supported=plan.supported,
        candidate_indices=plan.candidate_indices if plan.candidate_indices is not None else np.empty((len(source_keys),0),dtype=np.int32))
    metadata={"epoch":epoch,"artifact_sha256":file_sha256(artifact),"source_keys":source_keys,
              "target_keys":target_keys,"candidate_hash":plan.candidate_hash,
              "component_audit":plan.component_audit,"marginal_audit":plan.marginal_audit,
              "pairing_mode":plan.pairing_mode,"iterations":plan.iterations,
              "max_change":plan.max_change,"cost_scale":plan.cost_scale,"split":"internal_train_only"}
    atomic_json(artifact.with_suffix(".json"),metadata)
    return metadata


def replay_transport(directory: str | Path, epoch: int, source_keys: list[str], target_keys: list[str],
                     *,uniform: bool=False) -> tuple[SparseTransportPlan,dict]:
    root=Path(directory)
    available=sorted((int(p.stem.rsplit("_",1)[1]),p) for p in root.glob("plan_epoch_*.npz"))
    eligible=[(e,p) for e,p in available if e<=epoch]
    if not eligible:
        raise ValueError("No earlier A0 training transport plan; never manufacture a match")
    replayed,path=eligible[-1]
    metadata=json.loads(path.with_suffix(".json").read_text())
    if file_sha256(path)!=metadata["artifact_sha256"]:
        raise ValueError("A0 replay content checksum changed")
    if metadata["source_keys"]!=source_keys or metadata["target_keys"]!=target_keys or metadata["split"]!="internal_train_only":
        raise ValueError("A0 replay membership/order differs from the internal training cohort")
    with np.load(path,allow_pickle=False) as z:
        arrays={name:z[name].copy() for name in z.files}
    probabilities=arrays["probabilities"]
    if not np.isfinite(probabilities).all() or (probabilities<0).any() or not (probabilities.sum(1)>0).all():
        raise ValueError("Invalid A0 retained endpoint probabilities")
    if uniform:
        positive=probabilities>0
        probabilities=positive/positive.sum(1,keepdims=True)
    plan=SparseTransportPlan(arrays["target_indices"],probabilities,arrays["row_mass"],
        arrays["effective_neighbors"],arrays["supported"],metadata["iterations"],metadata["max_change"],
        metadata["cost_scale"],candidate_hash=metadata["candidate_hash"],marginal_audit=metadata["marginal_audit"],
        pairing_mode="uniform_candidates" if uniform else metadata["pairing_mode"],
        component_audit=metadata["component_audit"],candidate_indices=arrays["candidate_indices"])
    return plan,{"replayed_epoch":replayed,"requested_epoch":epoch,"artifact_sha256":metadata["artifact_sha256"],
                 "held_last_available_plan":epoch>available[-1][0],"uniform_on_positive_retained_endpoints":uniform,
                 "admission_inherited_from_A0":True,"candidate_hash":plan.candidate_hash}
