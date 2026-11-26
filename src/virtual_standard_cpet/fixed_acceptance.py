"""Independent training-stage acceptance, not full-study/evaluation acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .config import load_config
from .data import load_study_splits, compute_normalization, CPETTensorDataset
from .fixed_selection import load_selection, evaluate_selection
from .model import VirtualStandardCPET
from .utils import atomic_json, file_sha256


def accept_training(run_directory, *, validation=None, device=None):
    root=Path(run_directory)
    if (root/"FAILURE.json").exists():raise ValueError("A failed task cannot be accepted")
    report=json.loads((root/"TRAINING_COMPLETE.json").read_text())
    cfg=load_config(root/"config.resolved.yaml")
    records=[json.loads(line) for line in (root/"history.jsonl").read_text().splitlines() if line.strip()]
    joint=[r for r in records if r["stage"]=="uot_flow_joint"]
    count=report["completed_joint_epochs"]
    if [r["epoch"] for r in joint]!=list(range(1,count+1)):
        raise ValueError("Joint history has duplicate/missing epochs")
    if count>cfg.training.joint_epochs or count<1:
        raise ValueError("Training did not satisfy its budget")
    for stage,expected in (("masked_pretraining",cfg.training.pretrain_epochs),
                           ("target_self_flow",cfg.training.self_flow_epochs)):
        if [r["epoch"] for r in records if r["stage"]==stage]!=list(range(1,expected+1)):
            raise ValueError(f"Incomplete training stage: {stage}")
    patience=0;best=float("inf")
    for record in joint:
        if record["physics"] is not None or record["optimizer_skipped_batches"]:
            raise ValueError("Physics loss/optimizer skipping violates the numerical protocol")
        for field in ("loss","flow","validation_selection_score","validation_reference_only"):
            if not np.isfinite(record[field]):raise ValueError("Nonfinite training/selection history")
        if record["validation_selection_score"]<best:
            best=record["validation_selection_score"];patience=0
        else:patience+=1
        checkpoint=root/"checkpoints"/f"joint_epoch_{record['epoch']:03d}.pt"
        if file_sha256(checkpoint)!=record["checkpoint_sha256"]:
            raise ValueError("Epoch checkpoint checksum changed")
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        if (saved["selection"]["primary"]!=record["validation_selection_score"] or
            saved["selection"]["reference_only"]!=record["validation_reference_only"]):
            raise ValueError("Checkpoint selection scores do not match history")
        if any(not torch.isfinite(value).all() for value in saved["model"].values()):
            raise ValueError("Nonfinite saved parameter")
        if not all(key in saved for key in ("rng","optimizer","grad_scaler","ema_encoder")):
            raise ValueError("Checkpoint lacks resumable state")
        if cfg.model.query_only and (saved["ema_encoder"] is not None or
                                    any(k.startswith("encoder.") for k in saved["model"])):
            raise ValueError("Query-only checkpoint contains a source encoder")
        if not cfg.model.query_only and saved["ema_encoder"] is None:
            raise ValueError("Source-conditioned model lost its transport EMA")
    if count<cfg.training.joint_epochs and patience<cfg.training.early_stopping_patience:
        raise ValueError("Stopped before budget without satisfying early stopping")
    for line in (root/"numerical_audits.jsonl").read_text().splitlines():
        audit=json.loads(line)
        if audit["nonfinite_failure"]:raise ValueError("Nonfinite generated output was reported")
        if audit["stops_training_for_finite_violation"]:
            raise ValueError("Finite audit was incorrectly promoted to a stopping rule")
    if validation is None:
        train,val,_,_=load_study_splits(cfg.data)
        validation=CPETTensorDataset(val,compute_normalization(train,cfg.data.standard_device))
    cache=load_selection(cfg.training.fixed_selection_dir,validation)
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected={};bound={}
    for rule,field,alias in (("primary","validation_selection_score","best.pt"),
                             ("reference_only","validation_reference_only","best_reference_only.pt")):
        best_record=min(joint,key=lambda r:r[field])
        checkpoint=root/"checkpoints"/alias
        if file_sha256(checkpoint)!=best_record["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint is not the earliest minimum")
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model=VirtualStandardCPET(cfg.model,len(cfg.data.channels),len(cfg.data.static_columns)).to(device)
        model.load_state_dict(state["model"])
        score=evaluate_selection(model,cache,device,cfg,validation.stats)
        if not np.isclose(score[rule],best_record[field],rtol=1e-5,atol=1e-6):
            raise ValueError("Selected checkpoint failed independent fixed-query rescore")
        selected[rule]={"epoch":best_record["epoch"],"score":score[rule],"checkpoint_sha256":file_sha256(checkpoint)}
        bound[str(checkpoint.relative_to(root))]=file_sha256(checkpoint)
    for name in ("TRAINING_COMPLETE.json","config.resolved.yaml","training_objectives.json","history.jsonl","normalization.json"):
        bound[name]=file_sha256(root/name)
    for folder in ("uot","replay"):
        for path in sorted((root/folder).glob("*")):
            if path.is_file():bound[str(path.relative_to(root))]=file_sha256(path)
    execution = root / 'EXECUTION_CODE_PATCH.json'
    if execution.exists():
        evidence = json.loads(execution.read_text())
        if not evidence.get('files'):
            raise ValueError('Execution code binding is empty')
        for relative, checksum in evidence['files'].items():
            path = (root / relative).resolve()
            if (not path.is_relative_to(root.resolve()) or not path.is_file()
                    or file_sha256(path) != checksum):
                raise ValueError(f'Execution code binding changed: {relative}')
            bound[relative] = checksum
        bound['EXECUTION_CODE_PATCH.json'] = file_sha256(execution)
    accepted={"status":"training_accepted_pending_evaluation","completed_joint_epochs":count,
              "rescore_rules":["primary","reference_only"],"selected":selected,"files":bound,
              "selection_sha256":report["selection_sha256"],"full_study_accepted":False}
    atomic_json(root/"TRAINING_ACCEPTED.json",accepted)
    return accepted


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-dir",required=True)
    args=parser.parse_args();report=accept_training(args.run_dir)
    print(json.dumps({"status":report["status"],"selected":report["selected"]}))


if __name__=="__main__":main()
