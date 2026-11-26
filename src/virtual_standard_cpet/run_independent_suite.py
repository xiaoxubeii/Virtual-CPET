"""Native controller and independently recomputed acceptance for new baselines."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .data import CPETTensorDataset, NormalizationStats, compute_normalization, load_h5_split
from .config import load_config
from .independent_evaluation import ROUTES, distribution_metrics, evaluate_method
from .utils import atomic_json, file_sha256, utc_now


def check_bindings(plan):
    for item in plan["bindings"]:
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen input changed: {item['path']}")


def train_one(plan_path, seed, root):
    output = root / "training" / str(seed)
    output.parent.mkdir(exist_ok=True)
    with (root / f"train_{seed}.log").open("x") as stream:
        subprocess.run([sys.executable, "-m", "virtual_standard_cpet.independent_generator",
                        "--plan", str(plan_path), "--seed", str(seed), "--output", str(output)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def audit(plan_path, root, write=True):
    plan = json.loads(Path(plan_path).read_text())
    check_bindings(plan)
    cfg = load_config(plan["native_config"])
    stats = NormalizationStats.load(plan["normalization"])
    train = load_h5_split(plan["data"]["internal_h5"]["path"], "train", cfg.data)
    validation = load_h5_split(plan["data"]["internal_h5"]["path"], "val", cfg.data)
    external = load_h5_split(plan["data"]["external_h5"]["path"], "test", cfg.data)
    reference = load_h5_split(plan["data"]["external_reference"]["path"], "test", cfg.data)
    computed = compute_normalization(train)
    if computed != stats:
        raise ValueError("Saved normalization differs from training-only recomputation")
    # Reuse does not waive the original internal checkpoint-selection contract.
    for item in plan["comparators"]:
        checkpoint = torch.load(item["checkpoint"], map_location="cpu", weights_only=False)
        directory = Path(item["config"]).parent
        history = [json.loads(x) for x in (directory / "history.jsonl").read_text().splitlines()]
        joint = [x for x in history if x["stage"] == "uot_flow_joint"]
        if checkpoint["normalization"] != stats.__dict__:
            raise ValueError("Reused comparator scaler disagrees")
        if not math.isclose(checkpoint["best_validation"], min(x["validation_selection_score"] for x in joint), rel_tol=1.e-8):
            raise ValueError("Reused comparator selection is invalid")
        if file_sha256(item["checkpoint"]) != item["checkpoint_sha256"]:
            raise ValueError("Reused accepted checkpoint changed")
        verification = json.loads((directory / "verification.json").read_text())
        failed = {x["name"] for x in verification["checks"] if not x["passed"]}
        if failed - {"validation_improved"}:
            raise ValueError("Reused comparator has unaccepted failures")
    partitions = (train, validation, external, reference)
    if tuple(map(len, partitions)) != tuple(plan["cohort_counts"]):
        raise ValueError("Full cohort count mismatch")
    for i, left in enumerate(partitions):
        if len(set(left.exam_ids)) != len(left):
            raise ValueError("Duplicate examination ID")
        for right in partitions[i + 1:]:
            if set(left.exam_ids) & set(right.exam_ids):
                raise ValueError("Examination leakage between cohorts")
    for seed in plan["seeds"]:
        directory = root / "training" / str(seed)
        history = [json.loads(x) for x in (directory / "history.jsonl").read_text().splitlines()]
        stages = {name: [r for r in history if r["stage"] == name] for name in
                  ("masked_pretraining", "identity_warmup", "cycle_adversarial")}
        contract = json.loads((directory / "contract.json").read_text())
        if contract["external_data_opened_for_training"] or contract["train_records"] != len(train):
            raise ValueError("Invalid baseline training scope")
        if len(stages["masked_pretraining"]) != plan["baseline"]["pretrain_epochs"] or len(stages["identity_warmup"]) != plan["baseline"]["identity_epochs"]:
            raise ValueError("Warm-up budget changed")
        joint = stages["cycle_adversarial"]
        if not 1 <= len(joint) <= plan["baseline"]["joint_epochs"]:
            raise ValueError("Missing or excessive baseline training")
        if not all(math.isfinite(r["loss"]) for r in history):
            raise ValueError("Nonfinite training loss")
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
        if checkpoint["plan_sha256"] != file_sha256(plan_path) or checkpoint["seed"] != seed:
            raise ValueError("Wrong baseline checkpoint provenance")
        minimum = min(r["selection_score"] for r in joint)
        if not math.isclose(minimum, checkpoint["score"], rel_tol=1.e-9):
            raise ValueError("Best checkpoint did not minimize internal selection score")
        if not any(r["epoch"] == checkpoint["epoch"] and r["selection_score"] == minimum for r in joint):
            raise ValueError("Wrong selected epoch")
        if len(joint) < plan["baseline"]["joint_epochs"] and len(joint) - checkpoint["epoch"] != plan["baseline"]["patience"]:
            raise ValueError("Unjustified early termination")
        for row in history:
            expected = len(train.source_indices()) if row["stage"] == "cycle_adversarial" else len(train)
            if row["source_or_all_unique"] != expected:
                raise ValueError("Training omitted examinations")
            if row["stage"] == "cycle_adversarial" and row["reference_unique"] != len(train.reference_indices()):
                raise ValueError("Reference training omitted examinations")
        if checkpoint["normalization"] != stats.__dict__:
            raise ValueError("Invalid scaler in baseline checkpoint")
        if not all(torch.isfinite(v).all() for v in checkpoint["model"].values()):
            raise ValueError("Nonfinite model parameter")
    expected = [(kind, seed) for kind in ("direct", "ode", "cyclegan") for seed in plan["seeds"]] + [("anchor_only", plan["seeds"][0])]
    metric_checks = []
    common_distribution = None
    for kind, seed in expected:
        directory = root / "evaluation" / f"{kind}_{seed}"
        metrics = json.loads((directory / "metrics.json").read_text())
        pools = (validation.reference_indices(), validation.source_indices(), external.source_indices(), np.arange(len(reference)))
        sources = (validation, validation, external, reference)
        for route, indices, records in zip(ROUTES, pools, sources):
            with np.load(directory / f"{route}.npz", allow_pickle=False) as z:
                ids, pred, target, mask = z["exam_ids"], z["prediction"], z["target"], z["mask"]
                if not np.array_equal(ids, records.exam_ids[indices].astype(str)):
                    raise ValueError("Evaluation membership/order differs")
                dataset = CPETTensorDataset(records.subset(indices), stats)
                if not np.array_equal(target, dataset.y) or not np.array_equal(mask, records.y_mask[indices] & records.seq_mask[indices, :, None]):
                    raise ValueError("Evaluation targets or missing masks changed")
                if not np.isfinite(pred).all():
                    raise ValueError("Nonfinite generated output")
                errors = np.abs(pred[..., :3].astype(np.float64) - target[..., :3])
                valid = mask[..., :3]
                if route == "external_reference":
                    score = np.mean(np.where(valid, errors, 0).sum((1, 2)) / valid.sum((1, 2)))
                else:
                    score = np.mean([errors[..., c][valid[..., c]].mean() for c in range(3)])
                reported = metrics["routes"][route]["normalized_gas_mae"]
                if not math.isclose(float(score), reported, rel_tol=2.e-6, abs_tol=1.e-6):
                    raise ValueError("Independent gas-MAE recomputation differs")
                for c, name in enumerate(cfg.data.channels):
                    valid_cells = mask[..., c]
                    declared = metrics["routes"][route]["channels"][name]
                    if int(valid_cells.sum()) != declared["n"]:
                        raise ValueError("Channel denominator differs")
                    if valid_cells.any():
                        delta = pred[..., c][valid_cells].astype(np.float64) - target[..., c][valid_cells]
                        if not math.isclose(float(np.abs(delta).mean()), declared["mae"], rel_tol=2.e-6, abs_tol=1.e-6):
                            raise ValueError("Independent channel MAE differs")
                metric_checks.append({"kind": kind, "seed": seed, "route": route, "records": len(ids), "mae": float(score)})
        with np.load(directory / "distribution.npz", allow_pickle=False) as z:
            computed_distribution = distribution_metrics(z["prediction"], z["target"], z["mask"], z["phase"], z["seq"], metrics["distribution_scaling"])
            if not math.isclose(computed_distribution["mmd_squared_biased"], metrics["distribution"]["mmd_squared_biased"], abs_tol=1.e-10):
                raise ValueError("Distribution recomputation differs")
            if not np.array_equal(z["query_ids"], reference.exam_ids.astype(str)):
                raise ValueError("Reference distribution query membership changed")
            if not np.array_equal(z["source_ids"], external.exam_ids[z["source_indices"]].astype(str)):
                raise ValueError("Source distribution input membership changed")
            binding = {key: z[key].copy() for key in ("mask", "target", "phase", "seq", "source_indices")}
            if common_distribution is None:
                common_distribution = binding
            elif not all(np.array_equal(binding[k], common_distribution[k]) for k in binding):
                raise ValueError("Models did not receive common distribution inputs/support")
    report = {"passed": True, "trained_seeds": plan["seeds"], "models_evaluated": len(expected),
        "route_checks": metric_checks, "full_cohort_counts": list(map(len, partitions)),
        "normalization_recomputed_from_train": True, "examination_disjoint": True,
        "patient_independence_established": False, "plan_sha256": file_sha256(plan_path), "verified_at": utc_now()}
    if write:
        atomic_json(root / "INDEPENDENT_ACCEPTANCE.json", report)
    return report


def summarize(plan, root):
    rows = []
    for p in sorted((root / "evaluation").glob("*/metrics.json")):
        j = json.loads(p.read_text())
        for route in ROUTES:
            rows.append({"model": j["kind"], "seed": j["seed"] if j["kind"] != "anchor_only" else "",
                "route": route, "n": j["routes"][route]["records"],
                "normalized_gas_mae": j["routes"][route]["normalized_gas_mae"],
                "mmd_squared": j["distribution"]["mmd_squared_biased"],
                "distribution_n": j["distribution"]["records"],
                "source_permutation_change": j["source_permutation_change"],
                "query_change": j["query_change"], "parameters": j["parameters"]})
    with (root / "comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {}
    for kind in ("anchor_only", "direct", "ode", "cyclegan"):
        aggregate[kind] = {}
        for route in ROUTES:
            values = [r["normalized_gas_mae"] for r in rows if r["model"] == kind and r["route"] == route]
            aggregate[kind][route] = {"mean": float(np.mean(values)), "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None, "values": values}
    atomic_json(root / "SUMMARY.json", {"methods": aggregate, "seeds": plan["seeds"],
        "comparison_is": "common evaluation with reused Direct/ODE checkpoints and newly trained CycleGAN",
        "selection": plan["selection"], "limitations": plan["limitations"]})
    lines = ["# 独立生成器比较", "", "同一 v5.5.2 数据与评价接口；MAE 为训练标准差单位，越低越好。", "",
        "|方法|内部参考自重建|内部源循环|外部源循环|外部参考自重建|", "|---|---:|---:|---:|---:|"]
    for kind, routes in aggregate.items():
        cells = [f"{v['mean']:.4f}" + (f" ± {v['seed_sd']:.4f}" if v['seed_sd'] is not None else "") for v in routes.values()]
        lines.append("|" + "|".join([kind] + cells) + "|")
    lines += ["", "另见 comparison.csv 的条件分布 MMD、源输入打乱及运动方案改变诊断。", "",
        "Direct/ODE 复用已验收检查点；CycleGAN 为新训练。选模目标与训练阶段语义不同，不能称为同损失或同算法比较。",
        "内部与外部自重建仍沿用各自原有锚点协议。源保真较好不直接证明转换正确，分布匹配也不提供患者跨设备真值。",
        "所有 seed 和不利结果均保留；外部数据不选模；不宣称患者级隔离。"]
    (root / "RESULTS.zh.md").write_text("\n".join(lines) + "\n")


def run(plan_path, root, workers=1):
    plan = json.loads(Path(plan_path).read_text())
    check_bindings(plan)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    atomic_json(root / "STATE.json", {"phase": "training", "status": "running", "started_at": utc_now()})
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(train_one, Path(plan_path), s, root) for s in plan["seeds"]]
        for future in futures:
            future.result()
    atomic_json(root / "STATE.json", {"phase": "evaluation", "status": "running", "updated_at": utc_now()})
    for kind in ("cyclegan", "direct", "ode", "anchor_only"):
        for seed in plan["seeds"][:1] if kind == "anchor_only" else plan["seeds"]:
            directory = root / "evaluation" / f"{kind}_{seed}"
            model_path = root / "training" / str(seed) / "best.pt" if kind == "cyclegan" else None
            print(f"evaluate {kind} {seed}", flush=True)
            evaluate_method(plan_path, kind, seed, directory, model_path)
    audit(plan_path, root)
    summarize(plan, root)
    check_bindings(plan)
    # Bundle declared evidence, including predictions and model checkpoints.
    # Mutable progress is not bound as a final scientific artifact.
    members = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "STATE.json")
    inventory = {str(p.relative_to(root)): {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in members}
    atomic_json(root / "ARTIFACT_INVENTORY.json", inventory)
    with tarfile.open(root / "evidence.tar.gz", "w:gz") as archive:
        for p in members:
            archive.add(p, arcname=str(p.relative_to(root)), recursive=False)
        archive.add(root / "ARTIFACT_INVENTORY.json", arcname="ARTIFACT_INVENTORY.json")
    atomic_json(root / "STATE.json", {"phase": "complete", "status": "accepted", "finished_at": utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        audit(args.plan, args.output, write=False)
    else:
        run(args.plan, args.output, args.workers)


if __name__ == "__main__":
    main()
