"""Opt-in fixed-protocol orchestration around the native training objectives.

The native encoder, flow/direct objective, UOT solver and auxiliary losses are
reused. Selection uses live model weights; the encoder EMA is used for transport
only. Every completed epoch has a full, independently rescorable checkpoint.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import CPETTensorDataset, compute_normalization, load_study_splits, physiology_summaries
from .fixed_selection import load_selection, evaluate_selection
from .model import VirtualStandardCPET, update_ema
from .transport_replay import save_transport, replay_transport
from .utils import append_jsonl, atomic_json, file_sha256, save_yaml, set_seed, utc_now


def _rng_state(rng):
    return {"python":random.getstate(),"numpy":np.random.get_state(),
            "generator":rng.bit_generator.state,"torch":torch.random.get_rng_state(),
            "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _alias(source: Path, destination: Path):
    temporary=destination.with_suffix(".link.tmp")
    os.link(source,temporary)
    os.replace(temporary,destination)


def _save(path,model,ema,optimizer,scaler,rng,stats,stage,epoch,selection,tracking):
    if path.exists():
        raise FileExistsError(path)
    temporary=path.with_suffix(".tmp")
    torch.save({"model":model.state_dict(),"ema_encoder":ema.state_dict() if ema is not None else None,
        "optimizer":optimizer.state_dict(),"grad_scaler":scaler.state_dict(),"rng":_rng_state(rng),
        "normalization":stats.__dict__,"stage":stage,"epoch":epoch,
        "selection":selection,"tracking":tracking,
        "selection_weight_policy":"live_model; encoder EMA for transport only"},temporary)
    os.replace(temporary,path)
    _alias(path,path.parent/"last.pt")


def _keys(records,indices):
    return [f"{records.centers[int(records.center[i])]}::{records.exam_ids[i]}" for i in indices]


def _write_audits(path,stage,epoch,reports):
    for index,report in enumerate(reports):
        append_jsonl(path,{"stage":stage,"epoch":epoch,"ordinal":index,**report})


def run_fixed_fit(cfg: ExperimentConfig, training: CPETTensorDataset, validation: CPETTensorDataset,
                  run_directory, *, device=None) -> dict:
    """Dataset/batch -> full training and checkpoint-selection public seam.

This interface also supports small worked-data regression tests. Production CLI
additionally requires a frozen study lock and verified real input bindings.
"""
    from .train import _pretrain_epoch, _self_flow_epoch, _joint_epoch, _build_plan
    if not cfg.training.fixed_selection_dir or not cfg.training.numerical_audit_only or cfg.training.lambda_physics:
        raise ValueError("Fixed runtime requires a bound cache and numerical-audit-only protocol")
    if cfg.training.ode_steps!=16 or cfg.training.fullcurve_selection_steps!=16 or cfg.evaluation.ode_steps!=16:
        raise ValueError("Training, selection and evaluation must use 16 steps")
    root=Path(run_directory)
    if root.exists():
        raise FileExistsError(root)
    cache=load_selection(cfg.training.fixed_selection_dir,validation)
    if training.stats.__dict__!=validation.stats.__dict__:
        raise ValueError("Training and validation scalers differ")
    root.mkdir(parents=True)
    checkpoints=root/"checkpoints";checkpoints.mkdir()
    save_yaml(root/"config.resolved.yaml",cfg.to_dict())
    stats=training.stats;stats.save(root/"normalization.json")
    set_seed(cfg.training.seed)
    device=device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=VirtualStandardCPET(cfg.model,len(cfg.data.channels),len(cfg.data.static_columns)).to(device)
    ema=model.ema_encoder().to(device) if model.encoder is not None else None
    groups=[{"params":model.flow.parameters(),"lr":cfg.training.flow_lr}]
    if model.encoder is not None:
        groups.insert(0,{"params":model.encoder.parameters(),"lr":cfg.training.encoder_lr})
    optimizer=torch.optim.AdamW(groups,weight_decay=cfg.training.weight_decay)
    scaler=torch.amp.GradScaler("cuda",enabled=cfg.training.amp and device.type=="cuda",
                               init_scale=cfg.training.amp_init_scale)
    rng=np.random.default_rng(cfg.training.seed)
    loader=DataLoader(training,batch_size=cfg.training.batch_size,shuffle=True,
                      num_workers=cfg.training.num_workers,pin_memory=device.type=="cuda")
    source=training.records.source_indices(cfg.data.standard_device)
    reference=training.records.reference_indices(cfg.data.standard_device)
    if not len(source) or not len(reference):
        raise ValueError("No internal source/reference training pool")
    source_keys,reference_keys=_keys(training.records,source),_keys(training.records,reference)
    tracking={"primary_best":math.inf,"reference_best":math.inf,"primary_epoch":None,
              "reference_epoch":None,"patience":0}
    policy={"generator_weights":"live_model","ema_usage":"encoder transport only",
            "main":"reference + .1 cycle + .2 state + .1 dependence + .01 diversity; query-only reference + .01 diversity",
            "sensitivity":"reference_only","tie":"earlier","min_delta":0.,
            "early_stopping":"main rule only","transport_used_for_selection":False,
            "source_group_size":16,"reference_group_size":64,"draws":4,"steps":16}
    objective={"protocol":"fixed_internal_selection_v1","numerical_policy":"audit_only",
               "physiology_loss_computed":False,"selection_policy":policy,
               "query_only":cfg.model.query_only,"generator_mode":cfg.model.generator_mode,
               "checkpoint_storage":"complete model, encoder EMA, optimizer, scaler and RNG every epoch",
               "parameter_count":sum(p.numel() for p in model.parameters()),
               "selection_sha256":cache["metadata"]["selection_sha256"]}
    atomic_json(root/"training_objectives.json",objective)
    history=root/"history.jsonl";audit_path=root/"numerical_audits.jsonl"
    for stage,count in (("masked_pretraining",cfg.training.pretrain_epochs),
                        ("target_self_flow",cfg.training.self_flow_epochs)):
        if cfg.model.query_only and count:
            raise ValueError("Query-only must not use source/identity pretraining")
        for epoch in range(1,count+1):
            if stage=="masked_pretraining":
                metrics=_pretrain_epoch(model,loader,optimizer,scaler,device,cfg)
            else:
                metrics=_self_flow_epoch(model,training,reference,optimizer,scaler,device,cfg,rng)
            update_ema(ema,model.encoder,cfg.training.ema_decay)
            path=checkpoints/f"{stage}_epoch_{epoch:03d}.pt"
            _save(path,model,ema,optimizer,scaler,rng,stats,stage,epoch,None,tracking)
            record={"stage":stage,"epoch":epoch,"created_at":utc_now(),**metrics,
                    "checkpoint_sha256":file_sha256(path)}
            append_jsonl(history,record);print(json.dumps(record),flush=True)
    summaries=None if cfg.training.transport_replay_dir else physiology_summaries(
        training,preserve_missing=cfg.training.summary_preserve_missing)
    plan=None;completed=0
    try:
        for epoch in range(1,cfg.training.joint_epochs+1):
            if cfg.training.transport_replay_dir:
                plan,replay=replay_transport(cfg.training.transport_replay_dir,epoch,source_keys,reference_keys,
                                            uniform=cfg.training.replay_uniform_weights)
                atomic_json(root/"replay"/f"epoch_{epoch:03d}.json",replay)
            elif plan is None or (epoch-1)%cfg.uot.plan_update_epochs==0:
                plan=_build_plan(ema,training,source,reference,summaries,device,cfg)
                save_transport(plan,epoch,root/"uot",source_keys,reference_keys)
            metrics=_joint_epoch(model,ema,training,source,reference,plan,plan,optimizer,scaler,
                device,cfg,stats,rng,evidence_path=root/"private"/f"batches_epoch_{epoch:03d}.jsonl")
            _write_audits(audit_path,"training",epoch,metrics.pop("numerical_audits",[]))
            selection=evaluate_selection(model,cache,device,cfg,stats)
            _write_audits(audit_path,"selection",epoch,selection.pop("numerical_audits",[]))
            main_improved=selection["primary"]<tracking["primary_best"]
            secondary_improved=selection["reference_only"]<tracking["reference_best"]
            tracking["patience"]=0 if main_improved else tracking["patience"]+1
            if main_improved:
                tracking.update(primary_best=selection["primary"],primary_epoch=epoch)
            if secondary_improved:
                tracking.update(reference_best=selection["reference_only"],reference_epoch=epoch)
            path=checkpoints/f"joint_epoch_{epoch:03d}.pt"
            _save(path,model,ema,optimizer,scaler,rng,stats,"uot_flow_joint",epoch,selection,tracking)
            if main_improved:_alias(path,checkpoints/"best.pt")
            if secondary_improved:_alias(path,checkpoints/"best_reference_only.pt")
            record={"stage":"uot_flow_joint","epoch":epoch,"created_at":utc_now(),**metrics,
                    "validation_selection_score":selection["primary"],
                    "validation_reference_only":selection["reference_only"],"selection":selection,
                    "primary_improved":main_improved,"reference_only_improved":secondary_improved,
                    "checkpoint_sha256":file_sha256(path),"supported_source_rows":int(plan.supported.sum())}
            append_jsonl(history,record);print(json.dumps(record),flush=True)
            completed=epoch
            if tracking["patience"]>=cfg.training.early_stopping_patience:break
    except BaseException as error:
        atomic_json(root/"FAILURE.json",{"type":type(error).__name__,"message":str(error),
            "last_completed_joint_epoch":completed,"numerical_report":getattr(error,"report",None),
            "status":"failed; no automatic restart or nonfinite replacement"})
        raise
    if not completed:
        raise ValueError("No joint epoch completed; no trained checkpoint may be declared")
    report={"status":"training_complete_pending_evaluation","completed_joint_epochs":completed,
            "budget_joint_epochs":cfg.training.joint_epochs,
            "stop_reason":"early_stopping" if completed<cfg.training.joint_epochs else "budget",
            "selection_policy":policy,"selection_sha256":cache["metadata"]["selection_sha256"],
            "train_records":len(training),"validation_records":len(validation),
            "best_primary_epoch":tracking["primary_epoch"],"best_reference_only_epoch":tracking["reference_epoch"],
            "checkpoints":{name:file_sha256(checkpoints/name) for name in ("best.pt","best_reference_only.pt","last.pt")},
            "query_only":cfg.model.query_only,"evaluation_complete":False}
    atomic_json(root/"TRAINING_COMPLETE.json",report)
    return report


def train_fixed_protocol(cfg,config_path,run_id):
    """Production entrypoint, available only for a content-bound frozen study."""
    config=Path(config_path).resolve();study=config.parent.parent
    lock_path=study/"STUDY_LOCK.json"
    if not lock_path.exists():raise ValueError("Study is not frozen; no fixed-protocol production fit is allowed")
    lock=json.loads(lock_path.read_text())
    for relative,checksum in lock["files"].items():
        if file_sha256(study/relative)!=checksum:
            raise ValueError(f"Frozen study artifact changed: {relative}")
    plan=json.loads((study/"PREPARED_MATRIX.json").read_text())
    task=next((t for t in plan["tasks"] if t["id"]==run_id),None)
    if task is None or str(config)!=task["config"] or file_sha256(config)!=task["config_sha256"]:
        raise ValueError("Run/config is not in the frozen study")
    for item in plan["data"].values():
        if file_sha256(item["path"])!=item["sha256"]:raise ValueError("Frozen HDF5 changed")
    for dependency in task["dependencies"]:
        accepted=study/"runs"/dependency/"TRAINING_ACCEPTED.json"
        if not accepted.exists():raise ValueError(f"A0 dependency not accepted: {dependency}")
        for relative,checksum in json.loads(accepted.read_text())["files"].items():
            if file_sha256(accepted.parent/relative)!=checksum:
                raise ValueError(f"A0 dependency evidence changed: {dependency}/{relative}")
    training,validation,_,_=load_study_splits(cfg.data)
    stats=compute_normalization(training,cfg.data.standard_device)
    if stats.__dict__!=json.loads((study/"normalization.json").read_text()):
        raise ValueError("Train-only normalization no longer matches study")
    run=study/"runs"/run_id
    run_fixed_fit(cfg,CPETTensorDataset(training,stats),CPETTensorDataset(validation,stats),run)
    return run
