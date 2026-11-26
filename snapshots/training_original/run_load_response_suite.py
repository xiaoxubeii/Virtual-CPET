"""Train and evaluate the workload-response attention and three paired ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .config import load_config
from .utils import atomic_json, utc_now


VARIANTS = ("full", "no_stage", "no_lag", "no_patient")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(suite_dir: Path, variants: tuple[str, ...]) -> None:
    package = Path(__file__).resolve().parent
    project = package.parent
    suite_dir.mkdir(parents=True, exist_ok=True)
    baseline = package / "runs/direct_cpet_v4_1_20260927_direct_cpet_20260909"
    if not (baseline / "metrics.json").is_file():
        raise FileNotFoundError("The frozen, evaluated direct CPET baseline is required")
    baseline_config = load_config(baseline / "config.resolved.yaml").to_dict()
    source_hashes = {name: digest(package / name) for name in ("model.py", "config.py", "train.py", "evaluate.py")}
    results = {"baseline": summarize(baseline)}
    runs = {"baseline": {"path": str(baseline), "checkpoint_sha256": digest(baseline / "checkpoints/best.pt")}}
    for variant in variants:
        config = package / "configs/load_response_v1" / f"{variant}_20260909.yaml"
        candidate_config = load_config(config).to_dict()
        differences = {
            (section, key)
            for section in baseline_config
            for key in baseline_config[section]
            if baseline_config[section][key] != candidate_config[section][key]
        }
        expected = {("model", "load_response_attention")}
        if variant != "full":
            expected.add(("model", f"load_response_use_{variant.removeprefix('no_')}"))
        if differences != expected:
            raise ValueError(f"Uncontrolled config changes for {variant}: {differences ^ expected}")
        run_id = f"load_response_v1_{variant}_20260909"
        run_dir = package / "runs" / run_id
        checkpoint = run_dir / "checkpoints/best.pt"
        if not checkpoint.is_file():
            if run_dir.exists():
                raise RuntimeError(f"Incomplete run exists; inspect before resuming: {run_dir}")
            with (suite_dir / f"{variant}_train.log").open("x") as log:
                subprocess.run(
                    [sys.executable, "-m", "virtual_standard_cpet.train", "--config", str(config), "--run-id", run_id],
                    cwd=project, check=True, stdout=log, stderr=subprocess.STDOUT,
                )
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()).get("status") not in {
            "training_complete", "validation_complete"
        }:
            raise RuntimeError(f"Training has not completed: {run_dir}")
        if not (run_dir / "metrics.json").is_file():
            with (suite_dir / f"{variant}_evaluate.log").open("x") as log:
                subprocess.run(
                    [sys.executable, "-m", "virtual_standard_cpet.evaluate", "--run-dir", str(run_dir)],
                    cwd=project, check=True, stdout=log, stderr=subprocess.STDOUT,
                )
        results[variant] = summarize(run_dir)
        runs[variant] = {"path": str(run_dir), "config_sha256": digest(config),
                         "checkpoint_sha256": digest(checkpoint)}
        atomic_json(suite_dir / "progress.json", {"completed": list(results), "updated_at": utc_now()})
    for name, details in runs.items():
        output = suite_dir / f"{name}_transitions.json"
        if not output.is_file():
            subprocess.run(
                [sys.executable, "-m", "virtual_standard_cpet.evaluate_load_response_transitions",
                 "--run-dir", details["path"], "--output", str(output)],
                cwd=project, check=True, stdout=subprocess.DEVNULL,
            )
        results[name]["transitions"] = json.loads(output.read_text())["mae"]
    if "full" in runs:
        results["full_inference_only_ablations"] = {}
        for term in ("stage", "lag", "patient"):
            output = suite_dir / f"full_without_{term}_inference_only.json"
            if not output.is_file():
                subprocess.run(
                    [sys.executable, "-m", "virtual_standard_cpet.evaluate_load_response_transitions",
                     "--run-dir", runs["full"]["path"], "--output", str(output), "--disable", term],
                    cwd=project, check=True, stdout=subprocess.DEVNULL,
                )
            results["full_inference_only_ablations"][term] = json.loads(output.read_text())["mae"]
        results["paired_reference_bootstrap"] = paired_bootstrap(
            json.loads((suite_dir / "baseline_transitions.json").read_text()),
            json.loads((suite_dir / "full_transitions.json").read_text()),
        )
        results["retrained_ablation_bootstrap"] = {}
        full_transitions = json.loads((suite_dir / "full_transitions.json").read_text())
        for variant in ("no_stage", "no_lag", "no_patient"):
            if variant in runs:
                results["retrained_ablation_bootstrap"][variant] = paired_bootstrap(
                    full_transitions,
                    json.loads((suite_dir / f"{variant}_transitions.json").read_text()),
                )
    payload = {
        "created_at": utc_now(), "seed": 20260909, "source_sha256": source_hashes,
        "runs": runs, "results": results,
        "evidence_boundary": "Single-seed held-out comparison; unpaired cross-device cycle metrics are not paired standard-device ground truth.",
    }
    atomic_json(suite_dir / "results.json", payload)
    if all(name in results for name in ("baseline", *VARIANTS)):
        (suite_dir / "report.md").write_text(render_report(payload), encoding="utf-8")


def render_report(payload: dict) -> str:
    results = payload["results"]
    names = ("baseline", *VARIANTS)
    channels = ("VO2", "VCO2", "VE", "HR", "SpO2")
    lines = [
        "# CPET 负荷响应注意力：独立重训消融",
        "",
        f"生成时间：{payload['created_at']}；统一随机种子：{payload['seed']}。",
        "各配置除新响应模块的对应消融开关外，与归档直接生成基线一致。",
        "",
        "## COSMED 验证集 MAE",
        "",
        "| 模型 | VO₂ | VCO₂ | VE | HR | SpO₂ | 检查点选择分数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"baseline": "原始基线", "full": "完整模块", "no_stage": "无阶段约束",
              "no_lag": "无时延偏置", "no_patient": "无显式患者调节"}
    for name in names:
        row = results[name]
        values = [f"{row['cosmed_validation_mae'][channel]:.2f}" for channel in channels]
        lines.append(f"| {labels[name]} | " + " | ".join(values) +
                     f" | {row['best_validation_score']:.6f} |")
    lines.extend([
        "", "## 受试者级配对差值", "",
        "差值为候选模型减比较模型的逐受试者平均 MAE；负值表示候选模型误差较低。",
        "区间来自 2,000 次受试者级 bootstrap。", "",
        "| 比较 | 场景 | VO₂ 差值 [95% 区间] | HR 差值 [95% 区间] |",
        "|---|---|---:|---:|",
    ])
    comparisons = [("完整模块 − 原始基线", results["paired_reference_bootstrap"])]
    for name in ("no_stage", "no_lag", "no_patient"):
        comparisons.append((f"{labels[name]} − 完整模块",
                            results["retrained_ablation_bootstrap"][name]))
    for label, data in comparisons:
        for window, window_label in (("all", "全曲线"),
                                     ("exercise_onset_120s", "运动开始 120 秒"),
                                     ("recovery_onset_120s", "恢复开始 120 秒")):
            cells = []
            for channel in ("VO2", "HR"):
                item = data[window][channel]
                lo, hi = item["bootstrap_95_ci"]
                cells.append(f"{item['mean_candidate_minus_baseline']:+.2f} "
                             f"[{lo:+.2f}, {hi:+.2f}]")
            lines.append(f"| {label} | {window_label} | " + " | ".join(cells) + " |")
    lines.extend([
        "", "## 解释边界", "",
        "- 这是同一种子、同一验证集的描述性比较；验证集也用于检查点选择，区间不是独立测试集置信区间。",
        "- 无阶段约束只移除新模块中的阶段信息；原主干仍含阶段编码。",
        "- 无时延偏置仍保留相同的因果历史窗口；无显式患者调节仍保留原主干的患者状态。",
        "- 跨设备循环重建误差没有配对标准设备真值，不能证明临床标准化精度。",
        "- 注意力权重和单种子消融不能单独证明生理因果机制或算法原创性。",
        "", "原始结果见同目录 `results.json` 和 `*_transitions.json`。", "",
    ])
    return "\n".join(lines)


def summarize(run_dir: Path) -> dict:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return {
        "cosmed_validation_mae": {k: v["mae"] for k, v in metrics["cosmed_validation"]["channels"].items()},
        "internal_cycle_mae": {k: v["mae"] for k, v in metrics["internal_non_cosmed"]["cycle_channels"].items()},
        "external_cycle_mae": {k: v["mae"] for k, v in metrics["external_shanghai_feike"]["cycle_channels"].items()},
        "best_validation_score": json.loads((run_dir / "manifest.json").read_text())["best_validation_score"],
    }


def paired_bootstrap(baseline: dict, candidate: dict, samples: int = 2000) -> dict:
    if baseline["record_indices"] != candidate["record_indices"]:
        raise ValueError("Reference records differ between paired evaluations")
    if baseline["subject_group_indices"] != candidate["subject_group_indices"]:
        raise ValueError("Reference subject groups differ between paired evaluations")
    baseline_sum = np.asarray(baseline["per_record_absolute_error_sum"])
    candidate_sum = np.asarray(candidate["per_record_absolute_error_sum"])
    baseline_count = np.asarray(baseline["per_record_valid_points"])
    candidate_count = np.asarray(candidate["per_record_valid_points"])
    subject_groups = np.asarray(baseline["subject_group_indices"])
    if not np.array_equal(baseline_count, candidate_count):
        raise ValueError("Reference masks differ between paired evaluations")
    rng = np.random.default_rng(20260909)
    names = ("all", "exercise_onset_120s", "recovery_onset_120s")
    channels = ("VO2", "VCO2", "VE", "HR", "SpO2")
    result = {}
    for window, name in enumerate(names):
        result[name] = {}
        for channel, label in enumerate(channels):
            valid = baseline_count[:, window, channel] > 0
            delta = (
                candidate_sum[valid, window, channel] - baseline_sum[valid, window, channel]
            ) / baseline_count[valid, window, channel]
            if not len(delta):
                continue
            groups = subject_groups[valid]
            subject_delta = np.asarray([delta[groups == group].mean() for group in np.unique(groups)])
            draws = rng.integers(0, len(subject_delta), size=(samples, len(subject_delta)))
            lower, upper = np.quantile(subject_delta[draws].mean(axis=1), (0.025, 0.975))
            result[name][label] = {"records": int(len(delta)), "subjects": int(len(subject_delta)),
                                   "mean_candidate_minus_baseline": float(subject_delta.mean()),
                                   "bootstrap_95_ci": [float(lower), float(upper)]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, default=Path(__file__).resolve().parent / "runs/suites/load_response_v1")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    run(args.suite_dir.resolve(), tuple(args.variants))


if __name__ == "__main__":
    main()
