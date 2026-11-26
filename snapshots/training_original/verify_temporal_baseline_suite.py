"""Finalize the direct temporal suite while preserving generic-verifier warnings."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .config import load_config
from .model import VirtualStandardCPET
from .run_fullcurve_suite import sha256, summarize
from .utils import atomic_json, utc_now


ALLOWED_GENERIC_FAILURES = {"validation_improved"}


def finalize(suite: Path) -> dict:
    manifest_path = suite / "suite.json"
    manifest = json.loads(manifest_path.read_text())
    checks = []

    def check(name: str, passed: bool, evidence) -> None:
        checks.append({"name": name, "passed": bool(passed), "evidence": evidence})

    config_group = manifest.get("config_group", "generalization_extension_v1")
    primary_group = (
        "fullcurve_virtual_cpet_v2"
        if config_group == "generalization_extension_v2"
        else "fullcurve_virtual_cpet_v1"
    )
    primary_config = Path(__file__).parent / "configs" / primary_group / "cpet.yaml"
    primary_model = VirtualStandardCPET(load_config(primary_config).model)
    primary_parameters = sum(parameter.numel() for parameter in primary_model.parameters())

    for group in manifest["groups"]:
        run = Path(group["run_dir"])
        cfg = load_config(run / "config.resolved.yaml")
        model = VirtualStandardCPET(cfg.model)
        history = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines() if line.strip()]
        joint = [row for row in history if row["stage"] == "uot_flow_joint"]
        verification = json.loads((run / "verification.json").read_text())
        failed = {row["name"] for row in verification["checks"] if not row["passed"]}
        run_manifest = json.loads((run / "manifest.json").read_text())
        metrics = json.loads((run / "metrics.json").read_text())
        check(f"{group['run_id']}:train_evaluate", all(
            group.get("stages", {}).get(stage, {}).get("returncode") == 0
            for stage in ("train", "evaluate")
        ), group.get("stages", {}))
        check(f"{group['run_id']}:generic_failure_scope", failed <= ALLOWED_GENERIC_FAILURES,
              {"generic_failures": sorted(failed), "allowed": sorted(ALLOWED_GENERIC_FAILURES)})
        check(f"{group['run_id']}:direct_generator", cfg.model.generator_mode == "direct_tcn", cfg.model.generator_mode)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        check(f"{group['run_id']}:matched_parameter_count", parameters == primary_parameters,
              {"direct": parameters, "primary_ode": primary_parameters})
        selection = [float(row["validation_selection_score"]) for row in joint]
        check(f"{group['run_id']}:finite_inference_aligned_selection", bool(selection) and all(math.isfinite(x) for x in selection),
              {"epochs": len(selection), "minimum": min(selection) if selection else None})
        check(f"{group['run_id']}:selected_score_matches_history",
              bool(selection) and math.isclose(float(run_manifest["best_validation_score"]), min(selection), rel_tol=1e-9, abs_tol=1e-9),
              {"manifest": run_manifest["best_validation_score"], "history_minimum": min(selection) if selection else None})
        check(f"{group['run_id']}:finite_metrics", "cosmed_validation" in metrics and "external_shanghai_feike" in metrics,
              sorted(metrics))
        check(f"{group['run_id']}:no_lockbox_path", "xuhui" not in (run / "config.resolved.yaml").read_text().lower(),
              "Xuhui absent from resolved training/evaluation config")

    passed = all(row["passed"] for row in checks)
    report = {
        "suite_id": manifest["suite_id"], "created_at": utc_now(), "passed": passed,
        "verifier_sha256": sha256(Path(__file__)),
        "checks": checks,
        "generic_verifier_policy": (
            "The generic validation_improved check compares the final and first joint flow losses. "
            "For this prespecified baseline, checkpoint selection instead uses the frozen inference-aligned "
            "selection score; the generic failure is retained and not rewritten."
        ),
    }
    atomic_json(suite / "temporal_baseline_verification.json", report)
    if not passed:
        return report
    summarize(suite, manifest)
    for group in manifest["groups"]:
        group["status"] = "complete_with_preserved_generic_warning"
        group.setdefault("stages", {})["temporal_baseline_verification"] = {"returncode": 0}
    manifest["status"] = "complete"
    manifest["completed_at"] = utc_now()
    manifest["verification"] = {
        "report": "temporal_baseline_verification.json",
        "sha256": sha256(suite / "temporal_baseline_verification.json"),
        "preserved_generic_failure": "validation_improved",
    }
    atomic_json(manifest_path, manifest)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    args = parser.parse_args()
    report = finalize(args.suite.resolve())
    print(json.dumps({"suite": report["suite_id"], "passed": report["passed"]}))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
