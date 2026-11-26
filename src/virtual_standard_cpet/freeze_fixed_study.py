"""Verify interfaces and freeze a prepared matrix for the existing suite runner."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from .config import load_config
from .model import VirtualStandardCPET
from .utils import atomic_json, file_sha256, utc_now


def freeze_study(directory):
    root=Path(directory).resolve()
    if (root/"STUDY_LOCK.json").exists():raise FileExistsError("Study is already frozen")
    matrix=json.loads((root/"PREPARED_MATRIX.json").read_text())
    package=Path(__file__).resolve().parent;project=package.parents[1]
    source_hashes={p.name:file_sha256(p) for p in package.glob("*.py")}
    for item in matrix["data"].values():
        if file_sha256(item["path"])!=item["sha256"]:raise ValueError("Input HDF5 changed")
    for task in matrix["tasks"]:
        if file_sha256(task["config"])!=task["config_sha256"]:raise ValueError("Resolved task config changed")
    selection=json.loads((root/"private/selection.json").read_text())
    if (selection["anchor_algorithm_sha256"]!=source_hashes["model.py"] or
        file_sha256(root/"private/queries_anchors_rng.pt")!=selection["artifact_sha256"]):
        raise ValueError("Fixed query/anchor cache no longer matches the implementation")
    environment=dict(os.environ,PYTHONPATH=str(package.parent),
        VIRTUAL_FIXED_DATA_DIRECTORY=str(Path(matrix["data"]["internal_h5"]["path"]).parent),
        VIRTUAL_FIXED_REAL_CONFIG=matrix["tasks"][0]["config"],
        OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    with (root/"INTERFACE_TESTS.log").open("x") as stream:
        result=subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],
            cwd=project,env=environment,stdout=stream,stderr=subprocess.STDOUT)
    tests={"returncode":result.returncode,"log_sha256":file_sha256(root/"INTERFACE_TESTS.log"),
           "real_study_and_real_batch_interfaces_enabled":True,"completed_at":utc_now()}
    atomic_json(root/"INTERFACE_TESTS.json",tests)
    if result.returncode:raise RuntimeError("Interface tests failed; refuse to freeze")
    if source_hashes!={p.name:file_sha256(p) for p in package.glob("*.py")}:
        raise ValueError("Runtime changed during the interface tests")
    cfg=load_config(matrix["tasks"][0]["config"])
    model=VirtualStandardCPET(cfg.model,len(cfg.data.channels))
    parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
    ema_bytes=sum(p.numel()*p.element_size() for p in model.encoder.parameters())
    full_epoch_bytes=3*parameter_bytes+ema_bytes+1024**2
    max_per_fit=full_epoch_bytes*(cfg.training.pretrain_epochs+cfg.training.self_flow_epochs+cfg.training.joint_epochs)
    free=shutil.disk_usage(root).free
    pilot_required=4*max_per_fit+3*1024**3
    if free<pilot_required:raise RuntimeError("Insufficient capacity for the four unchanged-budget pilot fits")
    code=root/"code"/"virtual_standard_cpet";code.mkdir(parents=True)
    for path in package.glob("*.py"):shutil.copy2(path,code/path.name)
    groups=[]
    for task in matrix["tasks"]:
        groups.append({"label":task["id"],"variant":task["id"],"seed":task["seed"],
            "run_id":task["id"],"run_dir":str(root/"runs"/task["id"]),
            "config":task["config"],"config_sha256":task["config_sha256"],
            "study_stage":task["stage"],"dependencies":task["dependencies"],
            "status":"queued","stages":{}})
    # Preserve A0-before-A2 dependency order in the native sequential executor.
    groups.sort(key=lambda g:({"pilot":0,"seed1_completion":1,"remaining_seeds":2}[g["study_stage"]],
                              1 if g["run_id"].startswith("A2_") else 0,g["run_id"]))
    manifest={"suite_id":root.name,"fixed_protocol":True,"created_at":utc_now(),
        "status":"prepared","groups":groups,"admitted_stages":["pilot"],"python":sys.executable,
        "source_sha256":source_hashes,"datasets":matrix["data"],
        "minimum_free_before_fit_bytes":max_per_fit+2*1024**3,
        "full_objective":"48 fits plus evaluations and final acceptance; not yet achieved",
        "evidence_boundary":"Examination ID isolation only; user accepts recorded cross-partition trace overlap",
        "capacity":{"free_bytes_at_freeze":free,"estimated_max_bytes_per_fit":max_per_fit,
                    "estimated_max_48_fit_checkpoint_bytes":48*max_per_fit,
                    "all_48_capacity_available":free>=48*max_per_fit+3*1024**3,
                    "further_admission":"Requires additional capacity; never reduce budgets or delete old evidence"}}
    atomic_json(root/"suite.json",manifest)
    files={str(p.relative_to(root)):file_sha256(p) for p in root.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and p.name!="suite.json"}
    lock={"contract":"fixed_protocol_v1","created_at":utc_now(),"files":files,
          "protocol_sha256":matrix["protocol_sha256"],"task_count":48,
          "selection_sha256":matrix["selection_sha256"],"scope_complete":False,
          "trace_overlap_policy":matrix["trace_overlap"],"capacity":manifest["capacity"]}
    atomic_json(root/"STUDY_LOCK.json",lock)
    return lock


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--study",required=True)
    args=parser.parse_args();result=freeze_study(args.study)
    print(json.dumps({"status":"frozen","tasks":result["task_count"],"admitted_stages":["pilot"],
                      "capacity":result["capacity"]}))


if __name__=="__main__":main()
