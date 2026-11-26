from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import load_config
from .utils import atomic_json, utc_now


REQUIRED_ARTIFACTS = [
    "manifest.json",
    "config.resolved.yaml",
    "data_audit.json",
    "normalization.json",
    "history.jsonl",
    "checkpoints/pretrain.pt",
    "checkpoints/self_flow.pt",
    "checkpoints/best.pt",
    "checkpoints/last.pt",
    "metrics.json",
    "metrics.md",
    "generated_examples.npz",
]


def _python_imports_package(package_root: Path, forbidden: set[str]) -> list[str]:
    violations = []
    for path in package_root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if any(name == item or name.startswith(item + ".") for item in forbidden):
                    violations.append(f"{path.name}:{name}")
    return violations


def verify(run_dir: str | Path, write_report: bool = True) -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    package_root = Path(__file__).resolve().parent
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, evidence: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "evidence": evidence})

    missing = [name for name in REQUIRED_ARTIFACTS if not (run_dir / name).is_file() or (run_dir / name).stat().st_size == 0]
    check("required_artifacts", not missing, {"missing": missing})

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    check("manifest_status", manifest.get("status") == "validation_complete", manifest.get("status"))
    check(
        "standalone_run_location",
        "pace/v4" not in run_dir.as_posix() and package_root.name == "virtual_standard_cpet",
        {"run_dir": str(run_dir), "package_root": str(package_root)},
    )
    import_violations = _python_imports_package(package_root, {"vox_cpet", "pace_former"})
    check("no_pace_former_or_v4_imports", not import_violations, import_violations)

    cfg = load_config(run_dir / "config.resolved.yaml")
    check("time_grid_10_seconds", cfg.data.time_grid_seconds == 10, cfg.data.time_grid_seconds)
    check("cosmed_standard_device", cfg.data.standard_device == "COSMED", cfg.data.standard_device)
    check(
        "full_model_architecture",
        cfg.model.encoder_layers == 4
        and cfg.model.flow_layers == 4
        and cfg.model.hidden_dim == 128
        and cfg.model.state_dim == 64,
        {
            "encoder_layers": cfg.model.encoder_layers,
            "flow_layers": cfg.model.flow_layers,
            "hidden_dim": cfg.model.hidden_dim,
            "state_dim": cfg.model.state_dim,
        },
    )
    if cfg.model.source_anchor:
        check(
            "fullcurve_architecture_enabled",
            cfg.training.cycle_objective == "ode_reconstruction"
            and cfg.training.lambda_dependence > 0
            and cfg.training.lambda_diversity > 0,
            {
                "source_anchor": cfg.model.source_anchor,
                "disentangle_device": cfg.model.disentangle_device,
                "cycle_objective": cfg.training.cycle_objective,
                "lambda_dependence": cfg.training.lambda_dependence,
                "lambda_diversity": cfg.training.lambda_diversity,
            },
        )

    audit = json.loads((run_dir / "data_audit.json").read_text(encoding="utf-8"))
    overlap = audit["split_overlap"]
    check("zero_examination_overlap", all(value == 0 for value in overlap.values()), overlap)
    check(
        "reference_cohort_available",
        audit["reference_counts"]["train"] > 0 and audit["reference_counts"]["validation"] > 0,
        audit["reference_counts"],
    )
    check(
        "upstream_examination_split_preserved",
        audit["derived_split"]["split_strategy"] == "preserved_upstream_examination_split"
        and audit["isolation_scope"] == "examination; no patient identity guarantee",
        audit["derived_split"],
    )

    history = [json.loads(line) for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    stage_counts = {
        stage: sum(item["stage"] == stage for item in history)
        for stage in ["masked_pretraining", "target_self_flow", "uot_flow_joint"]
    }
    check(
        "training_stages_complete",
        stage_counts["masked_pretraining"] == cfg.training.pretrain_epochs
        and stage_counts["target_self_flow"] == cfg.training.self_flow_epochs
        and 1 <= stage_counts["uot_flow_joint"] <= cfg.training.joint_epochs,
        stage_counts,
    )
    self_flow = [item for item in history if item["stage"] == "target_self_flow"]
    joint = [item for item in history if item["stage"] == "uot_flow_joint"]
    if cfg.model.source_anchor:
        # Reference self-flow and joint source-to-reference flow are different
        # tasks and do not share a meaningful absolute loss baseline. Compare
        # joint epochs within the same objective instead.
        improved = joint[-1]["validation_flow"] < joint[0]["validation_flow"]
        validation_evidence = {
            "first_joint_validation": joint[0]["validation_flow"],
            "final_joint_validation": joint[-1]["validation_flow"],
        }
    else:
        improved = joint[-1]["validation_flow"] < self_flow[-1]["validation_flow"]
        validation_evidence = {
            "self_flow_validation": self_flow[-1]["validation_flow"],
            "final_validation": joint[-1]["validation_flow"],
        }
    check("validation_improved", improved, validation_evidence)
    if cfg.model.source_anchor:
        fullcurve_rows = [item for item in joint if item.get("validation_fullcurve")]
        check(
            "inference_aligned_checkpoint_selection",
            len(fullcurve_rows) == len(joint)
            and all(np.isfinite(item["validation_selection_score"]) for item in fullcurve_rows)
            and all(np.isfinite(item["validation_fullcurve"]["cycle"]) for item in fullcurve_rows),
            {
                "joint_epochs": len(joint),
                "audited_epochs": len(fullcurve_rows),
                "best_selection_score": min(item["validation_selection_score"] for item in fullcurve_rows),
            },
        )
    check(
        "uot_support_nontrivial",
        (
            joint[-1]["uot_supported_fraction"] >= 0.80
            if cfg.uot.cost_mode == "cpet" and cfg.uot.mass_mode == "unbalanced"
            else joint[-1]["uot_supported_fraction"] > 0.0
        ),
        {
            "supported_fraction": joint[-1]["uot_supported_fraction"],
            "required_minimum": (
                0.80 if cfg.uot.cost_mode == "cpet" and cfg.uot.mass_mode == "unbalanced" else 0.0
            ),
            "ablation": not (cfg.uot.cost_mode == "cpet" and cfg.uot.mass_mode == "unbalanced"),
        },
    )

    plan_files = sorted((run_dir / "uot").glob("plan_epoch_*.npz"))
    expected_updates = 1 + (stage_counts["uot_flow_joint"] - 1) // cfg.uot.plan_update_epochs
    plan_ok = len(plan_files) == expected_updates
    plan_shapes = []
    for path in plan_files:
        with np.load(path) as plan:
            shape = list(plan["probabilities"].shape)
            plan_shapes.append({"file": path.name, "shape": shape, "supported": int(plan["supported"].sum())})
            if cfg.uot.pairing_mode == "uniform_candidates":
                positive = plan["probabilities"] > 0
                counts = positive.sum(axis=1)
                expected = positive / np.maximum(counts[:, None], 1)
                sidecar = json.loads(path.with_suffix(".json").read_text())
                plan_ok = plan_ok and (
                    len(shape) == 2 and shape[0] > 0 and 0 < shape[1] <= cfg.uot.candidate_topk
                    and (counts > 0).all()
                    and np.allclose(plan["probabilities"], expected)
                    and plan["supported"].all() and sidecar["iterations"] == 0
                    and sidecar["marginal_audit"].get("transport_solver_used") is False
                )
            else:
                plan_ok = plan_ok and len(shape) == 2 and shape[0] > 0 and shape[1] == cfg.uot.endpoint_topk
    check("uot_plan_updates", plan_ok, plan_shapes)
    endpoint_effect_files = sorted((run_dir / "uot").glob("endpoint_effect_epoch_*.json"))
    endpoint_effect_ok = len(endpoint_effect_files) == expected_updates
    endpoint_effect = {}
    if endpoint_effect_files:
        endpoint_effect = json.loads(endpoint_effect_files[-1].read_text(encoding="utf-8"))
        endpoint_effect_ok = endpoint_effect_ok and 0.0 <= endpoint_effect["top1_endpoint_changed_fraction"] <= 1.0
    check("uot_directly_audits_flow_endpoints", endpoint_effect_ok, endpoint_effect)

    checkpoint = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    state_keys = checkpoint.get("model", {}).keys()
    check(
        "checkpoint_contains_encoder_and_flow",
        any(key.startswith("encoder.") for key in state_keys) and any(key.startswith("flow.") for key in state_keys),
        {"state_key_count": len(list(state_keys)), "stage": checkpoint.get("stage"), "epoch": checkpoint.get("epoch")},
    )
    if cfg.model.disentangle_device:
        check(
            "checkpoint_contains_disentangled_device_branch",
            any(key.startswith("encoder.device_state_head") for key in state_keys)
            and any(key.startswith("encoder.device_classifier") for key in state_keys),
            {"state_key_count": len(list(state_keys))},
        )

    metrics_text = (run_dir / "metrics.json").read_text(encoding="utf-8")
    metrics = json.loads(metrics_text)
    check("strict_json_metrics", "NaN" not in metrics_text and "Infinity" not in metrics_text, "strict JSON parsed")
    check(
        "cosmed_heldout_validation",
        metrics["cosmed_validation"]["records"] == audit["reference_counts"]["validation"]
        and metrics["cosmed_validation"]["channels"]["VO2"]["n"] > 0,
        {
            "records": metrics["cosmed_validation"]["records"],
            "vo2_points": metrics["cosmed_validation"]["channels"]["VO2"]["n"],
        },
    )
    check(
        "internal_and_external_validation",
        metrics["internal_non_cosmed"]["records"] > 0
        and metrics["external_shanghai_feike"]["records"] > 0,
        {
            "internal": metrics["internal_non_cosmed"]["records"],
            "external": metrics["external_shanghai_feike"]["records"],
        },
    )
    check(
        "physiology_and_gate_metrics",
        metrics["internal_non_cosmed"]["standard_physiology"]["all_nonnegative_fraction"] >= 0.99
        and metrics["external_shanghai_feike"]["standard_physiology"]["all_nonnegative_fraction"] >= 0.99
        and 0.0 <= metrics["internal_non_cosmed"]["gate_pass_rate"] <= 1.0
        and 0.0 <= metrics["external_shanghai_feike"]["gate_pass_rate"] <= 1.0,
        {
            "internal_gate": metrics["internal_non_cosmed"]["gate_pass_rate"],
            "external_gate": metrics["external_shanghai_feike"]["gate_pass_rate"],
        },
    )
    with np.load(run_dir / "generated_examples.npz") as examples:
        required_example_keys = {
            f"{domain}_{field}"
            for domain in ["internal", "external"]
            for field in ["exam_ids", "standard_y", "standard_y_uncertainty", "standard_load", "standard_phase", "standard_support"]
        }
        example_ok = required_example_keys.issubset(examples.files)
        example_ok = example_ok and examples["internal_standard_y"].shape[-2:] == (cfg.data.max_steps, len(cfg.data.channels))
        example_ok = example_ok and np.isfinite(examples["internal_standard_y"]).all()
        example_evidence = {
            "keys": sorted(examples.files),
            "internal_shape": list(examples["internal_standard_y"].shape),
            "external_shape": list(examples["external_standard_y"].shape),
        }
    check("generated_curve_examples", example_ok, example_evidence)

    passed = all(item["passed"] for item in checks)
    report = {
        "contract_version": "virtual-standard-cpet-verification-v1",
        "run_id": run_dir.name,
        "verified_at": utc_now(),
        "passed": passed,
        "checks": checks,
    }
    if write_report:
        atomic_json(run_dir / "verification.json", report)
        lines = ["# Run verification", "", f"Overall: **{'PASS' if passed else 'FAIL'}**", "", "| Check | Result |", "|---|---|"]
        lines.extend(f"| {item['name']} | {'PASS' if item['passed'] else 'FAIL'} |" for item in checks)
        (run_dir / "verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a completed standalone virtual-standard CPET run.")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    report = verify(args.run_dir)
    print(json.dumps({"run_id": report["run_id"], "passed": report["passed"]}))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
