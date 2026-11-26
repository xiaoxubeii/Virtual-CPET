"""Prepare the approved r2 48-fit local study without launching training.

Preparation is not a freeze or acceptance. The controller must subsequently
bind the implemented runtime, interface tests and capacity gates before fitting.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import load_config
from .data import CPETTensorDataset, compute_normalization, load_h5_split
from .fixed_selection import prepare_selection
from .utils import atomic_json, file_sha256, save_yaml, utc_now


PROTOCOL_SHA256="aa4ccda9978e6cdcfc178295854e3c925ff7eafad01f7df7ec53706d82d01c60"


def _keys(records):
    return [f"{records.centers[int(records.center[i])]}::{records.exam_ids[i]}" for i in range(len(records))]


def _trace_audit(partitions):
    groups=defaultdict(list)
    for label,records in partitions.items():
        for i,key in enumerate(_keys(records)):
            present=records.raw_seq_mask[i] if records.raw_seq_mask is not None else records.seq_mask[i]
            valid=records.y_mask[i,present,:4]
            values=np.where(valid,records.y[i,present,:4],0.).astype("<f4")
            time=records.time_seconds[i,present] if records.time_seconds is not None else np.flatnonzero(present)*10.
            digest=hashlib.sha256()
            for part in (np.asarray(time,dtype="<f8"),records.phase[i,present].astype("<i8"),
                         records.load[i,present].astype("<f4"),valid,values):
                digest.update(np.ascontiguousarray(part).tobytes())
            groups[digest.hexdigest()].append({"partition":label,"key":key})
    duplicates=[{"trace_sha256":digest,"members":members} for digest,members in groups.items() if len(members)>1]
    crossing=[g for g in duplicates if len(set(m["partition"] for m in g["members"]))>1]
    return {"contract":"exact-reader-core-trace-v1","channels":["VO2","VCO2","VE","HR","Power_Load"],
            "time_and_phase_included":True,"missing_masks_included":True,"tolerance":0,
            "duplicate_groups":duplicates,"cross_partition_groups":crossing,
            "automatic_removal_performed":False,"patient_identity_inferred":False}


def prepare_study(output, data_directory, baseline_config, protocol, *, allow_trace_overlap=False) -> dict:
    root=Path(output).resolve()
    data=Path(data_directory).resolve()
    baseline=Path(baseline_config).resolve()
    protocol=Path(protocol).resolve()
    if root.exists():
        raise FileExistsError(root)
    if file_sha256(protocol)!=PROTOCOL_SHA256:
        raise ValueError("The approved r2 protocol changed; do not silently prepare a different study")
    historical=json.loads((baseline.parent/"PLAN.json").read_text())
    names={"internal_h5":"cpet_dataset_internal_virtual_cpet_v5.h5",
           "external_h5":"cpet_dataset_external_liuyuan_virtual_cpet_v5.h5",
           "external_reference":"cpet_dataset_external_xuhui_virtual_cpet_v5.h5"}
    inputs={}
    for role,name in names.items():
        path=data/name
        actual=file_sha256(path)
        if actual!=historical["data"][role]["sha256"]:
            raise ValueError(f"Frozen {role} HDF5 content mismatch")
        inputs[role]={"path":str(path),"sha256":actual}
    producer=data.parent/"DERIVATIVE_MANIFEST.json"
    producer_data=json.loads(producer.read_text())
    reserved=producer_data["recipe"]["reserved_cohort"]
    reserved_path=data.parents[2]/Path(reserved["list"].split("artifacts/dataset/",1)[1])
    if file_sha256(reserved_path)!=reserved["sha256"]:
        raise ValueError("Historical human-compare reservation list content changed")
    with reserved_path.open(newline="",encoding="utf-8-sig") as handle:
        reserved_ids={row["examination_id"] for row in csv.DictReader(handle)}
    cfg=load_config(baseline)
    cfg.data.internal_h5=inputs["internal_h5"]["path"]
    cfg.data.external_h5=inputs["external_h5"]["path"]
    cfg.data.internal_only=True
    cfg.data.max_train_records=cfg.data.max_val_records=cfg.data.max_external_records=None
    partitions={"train":load_h5_split(cfg.data.internal_h5,"train",cfg.data),
                "validation":load_h5_split(cfg.data.internal_h5,"val",cfg.data),
                "external_source":load_h5_split(cfg.data.external_h5,"test",cfg.data),
                "external_reference":load_h5_split(inputs["external_reference"]["path"],"test",cfg.data)}
    counts=list(map(len,partitions.values()))
    if counts!=historical["cohort_counts"] or counts!=[8901,991,2380,2370]:
        raise ValueError(f"Frozen reader cohort counts differ: {counts}")
    train,val=partitions["train"],partitions["validation"]
    if (len(train.source_indices()),len(train.reference_indices()),len(val.source_indices()),len(val.reference_indices()))!=(7153,1748,796,195):
        raise ValueError("Frozen source/reference allocation changed")
    memberships={label:set(records.exam_ids.astype(str)) for label,records in partitions.items()}
    for label,ids in memberships.items():
        if len(ids)!=len(partitions[label]) or ids & reserved_ids:
            raise ValueError(f"Duplicate or reserved human-compare ID in {label}")
        for other,other_ids in memberships.items():
            if other!=label and ids & other_ids:
                raise ValueError(f"Examination overlap {label}/{other}")
    traces=_trace_audit(partitions)
    if traces["cross_partition_groups"] and not allow_trace_overlap:
        raise ValueError("Cross-partition core-trace overlap; stop before selecting or fitting")
    root.mkdir(parents=True)
    private=root/"private";private.mkdir()
    atomic_json(private/"core_trace_overlap.json",traces)
    atomic_json(private/"input_membership.json",{k:_keys(r) for k,r in partitions.items()})
    stats=compute_normalization(train)
    stats.save(root/"normalization.json")
    selection=prepare_selection(CPETTensorDataset(val,stats),cfg,private)
    cfg.training.fixed_selection_dir=str(private)
    cfg.training.lambda_physics=0.
    cfg.training.numerical_audit_only=True
    cfg.training.fullcurve_selection_steps=16
    cfg.training.ode_steps=16
    cfg.evaluation.ode_steps=16
    cfg.evaluation.noise_samples=4
    cfg.evaluation.max_internal_records=cfg.evaluation.max_external_records=None
    cfg.training.pretrain_epochs=5;cfg.training.self_flow_epochs=3;cfg.training.joint_epochs=50
    cfg.training.early_stopping_patience=10
    cfg.training.checkpoint_every=1
    if historical["seeds"]!=[20260909,20260910,20260911]:
        raise ValueError("Approved optimization seeds differ")
    tasks=[]
    configs=root/"resolved_configs";configs.mkdir()
    for seed in historical["seeds"]:
        for group in [f"A{i}" for i in range(5)]+[f"B{i}" for i in range(6)]:
            for architecture in (["direct","ode"] if group.startswith("A") else ["direct"]):
                item=deepcopy(cfg)
                task_id=f"{group}_{architecture}_{seed}"
                dependency=f"A0_{architecture}_{seed}"
                item.training.seed=seed
                item.model.generator_mode="direct_tcn" if architecture=="direct" else "ode"
                item.model.query_only=False
                item.model.source_anchor=item.model.anchor_input_enabled=True
                item.uot.cost_mode="euclidean" if group=="A1" else "cpet"
                item.uot.phase_normalized=group=="B3"
                weights=[.2,.3,.2,.15,.1,.05]
                if group=="B0":weights[2]=weights[3]=0.
                if group=="B1":weights[2]=0.
                if group=="B2":weights[3]=0.
                if group in ("B4","B5"):
                    multiplier=.5 if group=="B4" else 2.
                    weights[2]*=multiplier;weights[3]*=multiplier
                item.uot.component_weights=weights
                dependencies=[]
                if group in ("A2","A3"):
                    dependencies=[dependency]
                    item.training.transport_replay_dir=str(root/"runs"/dependency/"uot")
                    item.training.replay_uniform_weights=group=="A3"
                if group=="A2":
                    item.model.query_only=True
                    item.model.source_anchor=item.model.anchor_input_enabled=False
                    item.model.disentangle_device=item.model.condition_on_device_state=False
                    item.training.pretrain_epochs=item.training.self_flow_epochs=0
                    for field in ("lambda_state","lambda_cycle","lambda_adversarial","lambda_view","lambda_mask",
                                  "lambda_variance","lambda_uot_alignment","lambda_device","lambda_disentangle","lambda_dependence"):
                        setattr(item.training,field,0.)
                if group=="A4":item.model.anchor_input_enabled=False
                path=configs/f"{task_id}.yaml"
                save_yaml(path,item.to_dict())
                if load_config(path).to_dict()!=item.to_dict():
                    raise ValueError("Resolved configuration did not roundtrip")
                tasks.append({"id":task_id,"group":group,"architecture":architecture,"seed":seed,
                              "config":str(path),"config_sha256":file_sha256(path),"dependencies":dependencies,
                              "stage":"pilot" if seed==historical["seeds"][0] and group in ("A0","A2") else
                                      ("seed1_completion" if seed==historical["seeds"][0] else "remaining_seeds")})
    if len(tasks)!=48 or Counter(t["stage"] for t in tasks)!={"pilot":4,"seed1_completion":12,"remaining_seeds":32}:
        raise ValueError("Approved 48-task matrix does not close")
    (root/"protocol.md").write_bytes(protocol.read_bytes())
    report={"status":"prepared_not_frozen","study_id":root.name,"created_at":utc_now(),
            "protocol_sha256":PROTOCOL_SHA256,"data":inputs,"cohort_counts":counts,
            "baseline_config_sha256":file_sha256(baseline),"seeds":historical["seeds"],"tasks":tasks,
            "selection_sha256":selection["selection_sha256"],"normalization_sha256":file_sha256(root/"normalization.json"),
            "producer_manifest":{"path":str(producer),"sha256":file_sha256(producer)},
            "human_compare":{"path":str(reserved_path),"sha256":reserved["sha256"],"reserved_ids":len(reserved_ids),
                             "examination_overlap":0,"trace_reservation_rechecked":False},
            "isolation_scope":"examination; no patient identity guarantee",
            "trace_overlap":{"duplicate_groups":len(traces["duplicate_groups"]),
                             "cross_partition_groups":len(traces["cross_partition_groups"]),
                             "blocks_training":not allow_trace_overlap,
                             "policy_authority":"User: ignore trace verification and continue training" if allow_trace_overlap else "default isolation gate",
                             "no_trace_independence_claim":True},
            "training_started":False,"remaining_gates":["runtime_snapshot","real_batch_selection_tests","capacity","independent_freeze"]}
    atomic_json(root/"PREPARED_MATRIX.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--data-dir",required=True)
    parser.add_argument("--baseline-config",required=True)
    parser.add_argument("--protocol",required=True)
    parser.add_argument("--allow-trace-overlap",action="store_true",
                        help="Explicitly retain original splits; record trace overlap as advisory, not a clean-isolation result")
    args=parser.parse_args()
    report=prepare_study(args.output,args.data_dir,args.baseline_config,args.protocol,
                         allow_trace_overlap=args.allow_trace_overlap)
    print(json.dumps({"status":report["status"],"tasks":len(report["tasks"]),"cohort_counts":report["cohort_counts"]}))


if __name__=="__main__":main()
