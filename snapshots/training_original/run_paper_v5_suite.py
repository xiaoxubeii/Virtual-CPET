"""Freeze, train and evaluate the current manuscript's 12-run v5 design."""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .config import load_config
from .model import VirtualStandardCPET
from .run_fullcurve_suite import execute, prepare as prepare_child, sha256, SEEDS
from .utils import atomic_json, utc_now


def comparison_config(config):
    config = copy.deepcopy(config)
    config["model"].pop("generator_mode")
    config["uot"].pop("cost_mode")
    config["data"].pop("seed")
    config["training"].pop("seed")
    return config


def prepare(suite_id: str, paper: Path, dataset: Path | None = None,
            direct_config_group: str = "direct_paper_v5",
            ode_config_group: str = "fullcurve_paper_v5",
            preflight_run_id: str | None = None, minimum_free_gib: float = 20) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", suite_id):
        raise ValueError("Invalid suite identifier")
    package = Path(__file__).resolve().parent
    suite = package / "runs/suites" / suite_id
    if suite.exists():
        raise FileExistsError(suite)
    dataset = (dataset or package.parent / "artifacts/dataset/derivatives/virtual_cpet_paper_standard_v5_20261008").resolve()
    export = json.loads((dataset / "TRAINING_EXPORT_MANIFEST.json").read_text())
    if export["status"] != "passed":
        raise ValueError("Paper derivative verification is not passed")
    for item in export["exports"].values():
        if sha256(dataset / item["path"]) != item["sha256"]:
            raise ValueError("Paper dataset export changed")
    input_audit_path = dataset / "MODEL_INPUT_AUDIT.json"
    input_audit = None
    if input_audit_path.exists():
        input_audit = json.loads(input_audit_path.read_text())
        if (input_audit["status"] != "passed"
                or input_audit["export_manifest_sha256"] != sha256(dataset / "TRAINING_EXPORT_MANIFEST.json")):
            raise ValueError("Model-input audit does not match the selected export")
    if minimum_free_gib < 5 or shutil.disk_usage(package).free < minimum_free_gib * 1024**3:
        raise RuntimeError(f"Require at least {max(5, minimum_free_gib)} GiB free disk space")
    suite.mkdir(parents=True)
    suites = {}
    groups = []
    common = None
    parameter_counts = {}
    for kind, config_group, variants in (
        ("direct_cpet", direct_config_group, (("Direct CPET temporal", "cpet"),)),
        ("direct_euclidean", direct_config_group, (("Direct Euclidean temporal", "euclidean"),)),
        ("ode", ode_config_group, None),
    ):
        child = prepare_child(f"{suite_id}_{kind}", config_group=config_group, variants=variants,
                              minimum_free_gib=minimum_free_gib)
        manifest = json.loads((child / "suite.json").read_text())
        manifest["design"] = f"Paper v5 factorial cell(s): {kind}; three paired seeds; fresh full-cohort training"
        for group in manifest["groups"]:
            if kind != "ode":
                group["variant"] = kind
            cfg = load_config(group["config"])
            for key, export_name in (("internal_h5", "internal"), ("external_h5", "external_liuyuan")):
                if Path(getattr(cfg.data, key)).resolve() != (dataset / export["exports"][export_name]["path"]).resolve():
                    raise ValueError("Factorial config does not use the selected derivative")
            if cfg.data.patent_contract or any(getattr(cfg.data, k) is not None for k in (
                    "max_train_records", "max_val_records", "max_external_records")):
                raise ValueError("Unexpected deployment policy or record cap")
            actual_common = comparison_config(cfg.to_dict())
            if common is None:
                common = actual_common
            elif common != actual_common:
                raise ValueError("Unexpected non-factorial configuration difference")
            count = sum(p.numel() for p in VirtualStandardCPET(
                cfg.model, len(cfg.data.channels), len(cfg.data.static_columns)).parameters() if p.requires_grad)
            parameter_counts[group["run_id"]] = count
            groups.append(dict(group, child_suite=str(child)))
        atomic_json(child / "suite.json", manifest)
        suites[kind] = str(child)
    if len(groups) != 12 or len(set(parameter_counts.values())) != 1:
        raise ValueError("Paper factorial count/capacity mismatch")
    analysis = suite / "analysis"
    analysis.mkdir()
    analyses = {}
    for name in ("evaluate_generalization_extension.py", "evaluate_liuyuan_roundtrip.py", "evaluate_fullcurve_suite.py",
                 "build_spo2_sensitivity.py"):
        shutil.copy2(paper / "code" / name, analysis / name)
        analyses[name] = sha256(analysis / name)
    datasets = {name: {"path": str(dataset / entry["path"]), "sha256": entry["sha256"]}
                for name, entry in export["exports"].items()}
    protocol = {
        "suite_paths": suites,
        "datasets": {"xuhui": datasets["external_xuhui"], "liuyuan": datasets["external_liuyuan"]},
        "source": "current manuscript and supplement; new v5 cohort, no historical result reuse",
        "external_draws": 4, "source_cycle_reverse_draws": 1,
        "support_percentiles": [.8, .9, .95, .975],
        "independent_diagnostic_records": 128,
    }
    atomic_json(suite / "external_protocol.json", protocol)
    manifest = {
        "suite_id": suite_id, "status": "prepared", "created_at": utc_now(),
        "python": sys.executable, "suite_paths": suites, "groups": groups,
        "dataset_exports": datasets, "data_export_manifest_sha256": sha256(dataset / "TRAINING_EXPORT_MANIFEST.json"),
        "model_input_audit": None if input_audit is None else {
            "path": str(input_audit_path), "sha256": sha256(input_audit_path)},
        "paper_sources": {name: {"path": str(paper / name), "sha256": sha256(paper / name)}
                          for name in ("manuscript.tex", "supplement.tex")},
        "analysis_sha256": analyses, "external_protocol_sha256": sha256(suite / "external_protocol.json"),
        "parameters": parameter_counts, "common_config": common, "seeds": list(SEEDS),
        "minimum_launch_free_gib": minimum_free_gib,
        "allowed_failed_check": "validation_improved only; original failed values retained, as in the manuscript",
        "stages": {},
        "scope": "12 factorial trainings, four reconstruction diagnostics, configured-channel and endpoint metrics, support coverage, 128-record source interventions and fixed-kernel MMD",
        "primary_channels": ["VO2", "VCO2", "VE", "HR"],
        "primary_gas_channels": ["VO2", "VCO2", "VE"],
        "secondary_channels": common["data"]["channels"][4:],
        "excluded_historical_experiments": "Older masking/proxy baselines and unreported component explorations are not current-paper experiments",
        "mask_policy": "producer channel validity; missing load/phase or empty window excluded per point; no interpolation or patent-contract filters",
        "preflight": {"run_id": preflight_run_id, "formal_result": False,
                      "purpose": "one-epoch functional data/train/eval check, not a quality or efficacy result"},
        "evidence_boundary": "Unpaired computational generation/reconstruction; no paired patient-specific cross-device accuracy",
    }
    atomic_json(suite / "experiment_manifest.json", manifest)
    (suite / "README.md").write_text(
        "# Current-paper v5 complete rerun\n\n"
        "12 fresh full-data runs: direct/ODE x CPET-informed/Euclidean UOT x three paired seeds.\n"
        f"All models have {next(iter(parameter_counts.values())):,} trainable parameters; "
        f"{common['training']['pretrain_epochs']} pretrain + "
        f"{common['training']['self_flow_epochs']} self-generation + up to "
        f"{common['training']['joint_epochs']} joint epochs; "
        f"early-stopping patience {common['training']['early_stopping_patience']}.\n"
        f"Internal: {export['validation']['internal']['train']['examinations']} training and "
        f"{export['validation']['internal']['val']['examinations']} validation examinations from four centers.\n"
        f"External: Liuyuan {export['validation']['external_liuyuan']['test']['examinations']} source records and "
        f"Xuhui {export['validation']['external_xuhui']['test']['examinations']} reference records, test only.\n"
        "One worker; existing training processes and previous results are untouched.\n"
        "Missing protocol positions are masked, not treated as measured rest/0 W. Phase transitions remain as declared in the derivative.\n"
        "No deployment-template or patent-contract policy is enabled.\n"
        "Code, resolved configs, data hashes and analysis programs are frozen in child suites.\n"
        "Progress: experiment_manifest.json, status.json, queue.log and child suite logs/history files.\n"
        "After all 12 runs pass their artifact and verification checks, external-center and ODE audit analyses run automatically.\n"
        "Only the generic validation_improved check may remain failed, explicitly recorded; no other failed check is waived.\n"
        "Outputs remain in this suite; manuscript values and old figures are not replaced automatically.\n"
        "Earlier within-record masking baselines and unreported component explorations are outside the current manuscript scope.\n",
        encoding="utf-8")
    return suite


def run(suite: Path, workers: int = 1):
    if workers < 1:
        raise ValueError('workers must be positive')
    path = suite / "experiment_manifest.json"
    manifest = json.loads(path.read_text())
    with (suite / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for name, item in manifest["dataset_exports"].items():
                if sha256(Path(item["path"])) != item["sha256"]:
                    raise ValueError(f"Input dataset changed: {name}")
            for name, digest in manifest["analysis_sha256"].items():
                if sha256(suite / "analysis" / name) != digest:
                    raise ValueError("Frozen analysis code changed")
            if sha256(suite / "external_protocol.json") != manifest["external_protocol_sha256"]:
                raise ValueError("Frozen external protocol changed")
            manifest.update(status="running", pid=os.getpid(), started_at=utc_now(), workers=workers)
            for kind in ("direct_cpet", "direct_euclidean", "ode"):
                child = Path(manifest["suite_paths"][kind])
                atomic_json(suite / "status.json", {"stage": "training_and_evaluation", "child_suite": kind, "updated_at": utc_now()})
                atomic_json(path, manifest)
                if json.loads((child / "suite.json").read_text())["status"] != "complete":
                    execute(child, workers=workers, allowed_verification_failures=frozenset({"validation_improved"}))
                manifest["groups"] = [dict(g, child_suite=child_path)
                                      for child_path in manifest["suite_paths"].values()
                                      for g in json.loads((Path(child_path) / "suite.json").read_text())["groups"]]
                atomic_json(path, manifest)
            code_root = Path(manifest["suite_paths"]["direct_cpet"]) / "code"
            env = {**os.environ, "VIRTUAL_CPET_CODE_ROOT": str(code_root)}
            env.pop("PYTHONPATH", None)
            outputs = suite / "results"
            outputs.mkdir(exist_ok=True)
            stages = (
                ("spo2_cohort_sensitivity", "build_spo2_sensitivity.py", ["--config", manifest["groups"][0]["config"],
                    "--output-dir", str(outputs / "cohort")]),
                ("external_reference", "evaluate_generalization_extension.py", ["--output-dir", str(outputs / "external"),
                    "--analysis-manifest", str(suite / "external_protocol.json")]),
                ("external_source", "evaluate_liuyuan_roundtrip.py", ["--output-dir", str(outputs / "external"),
                    "--figures-dir", str(outputs / "private_figures"), "--analysis-manifest", str(suite / "external_protocol.json")]),
                ("ode_source_distribution_audit", "evaluate_fullcurve_suite.py", ["--suite", manifest["suite_paths"]["ode"],
                    "--output", str(outputs / "ode_audit" / "fullcurve_diagnostics.json"), "--max-records", "128"]),
            )
            for name, script, args in stages:
                if manifest["stages"].get(name, {}).get("returncode") == 0:
                    continue
                atomic_json(suite / "status.json", {"stage": name, "updated_at": utc_now()})
                with (suite / f"{name}.log").open("a") as log:
                    process = subprocess.run([sys.executable, str(suite / "analysis" / script), *args],
                                             cwd=code_root, env=env, stdout=log, stderr=subprocess.STDOUT)
                manifest["stages"][name] = {"returncode": process.returncode, "completed_at": utc_now()}
                atomic_json(path, manifest)
                if process.returncode:
                    raise RuntimeError(f"{name} failed; see {name}.log")
            for output in ("cohort/spo2_sensitivity.json", "external/summary.json", "external/liuyuan_roundtrip_summary.json",
                           "ode_audit/fullcurve_diagnostics.json"):
                if not (outputs / output).is_file():
                    raise RuntimeError(f"Missing final analysis output: {output}")
                json.loads((outputs / output).read_text())
            from .summarize_paper_factorial import summarize as summarize_factorial
            summarize_factorial(suite)
            manifest.update(status="complete", completed_at=utc_now())
        except BaseException as error:
            manifest.update(status="failed", error=repr(error), updated_at=utc_now())
            raise
        finally:
            atomic_json(path, manifest)
            atomic_json(suite / "status.json", {"status": manifest["status"], "updated_at": utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch")
    action.add_argument("--execute", type=Path)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--direct-config-group", default="direct_paper_v5")
    parser.add_argument("--ode-config-group", default="fullcurve_paper_v5")
    parser.add_argument("--preflight-run-id")
    parser.add_argument("--minimum-free-gib", type=float, default=20)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.execute:
        run(args.execute.resolve(), workers=args.workers)
        return
    if args.paper is None:
        parser.error("--launch requires --paper")
    suite = prepare(args.launch, args.paper.resolve(), args.dataset,
                    args.direct_config_group, args.ode_config_group, args.preflight_run_id,
                    args.minimum_free_gib)
    code_root = Path(json.loads((suite / "experiment_manifest.json").read_text())["suite_paths"]["direct_cpet"]) / "code"
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}
    env.pop("PYTHONPATH", None)
    with (suite / "queue.log").open("x") as log:
        process = subprocess.Popen([sys.executable, "-m", "virtual_standard_cpet.run_paper_v5_suite", "--execute", str(suite), '--workers', str(args.workers)],
                                   cwd=code_root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    atomic_json(suite / "launch.json", {"pid": process.pid, "created_at": utc_now()})
    print(json.dumps({"suite": str(suite), "pid": process.pid, "runs": 12}))


if __name__ == "__main__":
    main()
