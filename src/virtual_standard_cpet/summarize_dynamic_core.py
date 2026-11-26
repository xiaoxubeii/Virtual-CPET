"""Report the dynamic/local 2x2 and endpoint-vs-regularizer controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from .summarize_dynamic import paired_summary, checkpoint_hash
from .utils import atomic_json

CONTRASTS = [("A", "E"), ("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("A", "D")]
CHANNELS = ["VO2", "VCO2", "VE", "HR", "SpO2"]


def summarize(suite):
    manifest = json.loads((suite / "suite.json").read_text())
    paths = {g["group"]: Path(g["run_dir"]) for g in manifest["groups"]}
    arrays = {g: dict(np.load(p / "masked_challenge.npz")) for g, p in paths.items()}
    metrics = {g: json.loads((p / "metrics.json").read_text()) for g, p in paths.items()}
    initial = {g: checkpoint_hash(p / "checkpoints/self_flow.pt") for g, p in paths.items()}
    hashes = [json.loads(f.read_text())["candidate_sha256"] for p in paths.values() for f in (p / "uot").glob("plan_epoch_*.json")]
    audit = {"same_initial_weights": len(set(initial.values())) == 1,
             "same_candidates": bool(hashes) and len(set(hashes)) == 1, "initial_sha256": initial}
    challenges = {}
    for key in sorted(k[:-7] for k in arrays["A"] if k.endswith("_errors")):
        for g in paths:
            for suffix in ("_ids", "_subjects", "_counts"):
                if not np.array_equal(arrays[g][key + suffix], arrays["A"][key + suffix]):
                    raise ValueError(f"Challenge mismatch: {g} {key} {suffix}")
        subjects = arrays["A"][key + "_subjects"]
        errors = {g: a[key + "_errors"] for g, a in arrays.items()}
        comparisons = {}
        for new, old in CONTRASTS:
            comparisons[new + "-" + old] = {
                "gas_mean": paired_summary(errors[new][:, :3].mean(1), errors[old][:, :3].mean(1), subjects),
                "channels": {c: paired_summary(errors[new][:, i], errors[old][:, i], subjects) for i, c in enumerate(CHANNELS)}}
        interaction = paired_summary((errors["A"] - errors["B"])[:, :3].mean(1),
                                     (errors["C"] - errors["D"])[:, :3].mean(1), subjects)
        interaction.pop("relative_reduction_percent", None)
        challenges[key] = {"comparisons": comparisons, "interaction_cost_by_mass": interaction}
    mechanism = {}
    for new, old in CONTRASTS:
        a = dict(np.load(paths[new] / "uot/flow_endpoint_plan_epoch_001.npz"))
        b = dict(np.load(paths[old] / "uot/flow_endpoint_plan_epoch_001.npz"))
        # Admission depends on the primary plan even when E uses another endpoint plan.
        admitted_a = np.load(paths[new] / "uot/plan_epoch_001.npz")["supported"]
        admitted_b = np.load(paths[old] / "uot/plan_epoch_001.npz")["supported"]
        common = admitted_a & admitted_b
        changed = a["target_indices"][:, 0] != b["target_indices"][:, 0]
        mechanism[new + "-" + old] = {"top1_changed_all": float(changed.mean()),
            "common_admitted_rows": int(common.sum()),
            "top1_changed_common_admitted": float(changed[common].mean()) if common.any() else None}
    primary = challenges["external_exercise_60s"]["comparisons"]["A-E"]["gas_mean"]
    if primary["subjects"] < 2:
        conclusion = "主要终点受试者不足，不能判定。"
    elif primary["ci95"][1] < 0:
        conclusion = "主要外部运动期遮蔽任务支持本轮端点耦合方案较仅正则对照误差降低；仅限本种子和任务，不能推断跨设备真实性或临床效果。"
    elif primary["ci95"][0] > 0:
        conclusion = "主要外部运动期遮蔽任务中端点耦合方案误差更高，本轮不支持其优于仅正则对照。"
    else:
        conclusion = "主要外部运动期遮蔽任务的配对差值区间跨零，本轮尚不能确认端点耦合方案优于仅正则对照。"
    if not (audit["same_initial_weights"] and audit["same_candidates"]):
        conclusion += " 初始状态或候选一致性未通过，不能宣称严格固定状态端点审计。"
    histories = {g: [json.loads(l) for l in (p / "history.jsonl").read_text().splitlines() if l.strip()]
                 for g, p in paths.items()}
    result = {"conclusion": conclusion, "primary": "external_exercise_60s A-E gas mean normalized MAE",
              "audit": audit, "mechanism": mechanism, "challenges": challenges, "full_metrics": metrics,
              "training": {g: [r for r in h if r["stage"] == "uot_flow_joint"] for g, h in histories.items()}}
    atomic_json(suite / "results.json", result)
    lines = ["# 新机制下原五组实验结论", "", conclusion, "",
             "A=动态CPET-UOT端点，B=欧氏UOT端点，C=动态CPET平衡OT端点，D=欧氏平衡OT端点，E=动态CPET-UOT状态对齐正则+独立欧氏平衡OT端点。全部开启同一局部支持监督。", "",
             "全量训练5+3+20轮，单一种子20260828；训练为近似辅助路径，最终ODE评价为RK4 16步。主要比较为外部运动期A-E，其余为未作多重校正的探索性比较。", "",
             f"初始权重一致：{audit['same_initial_weights']}；候选一致：{audit['same_candidates']}。", "",
             "## 所有遮蔽预测任务", "", "正百分比=误差降低，负百分比=变差；真实被遮蔽观测点的源设备预测，不是跨设备配对真值。CI为受试者配对bootstrap，不包含训练随机性。", "",
             "|任务|比较|受试者|气体综合误差降低%|差值95%区间|", "|---|---|---:|---:|---|"]
    for key, task in challenges.items():
        for label, comparison in task["comparisons"].items():
            p = comparison["gas_mean"]
            lines.append(f"|{key}|{label}|{p['subjects']}|{p.get('relative_reduction_percent')}|{p['ci95']}|")
        lines += ["", f"{key} 二因素交互(A-B)-(C-D)：{task['interaction_cost_by_mass']['difference']}，95%区间{task['interaction_cost_by_mass']['ci95']}。", ""]
        if key != sorted(challenges)[-1]:
            lines += ["|任务|比较|受试者|气体综合误差降低%|差值95%区间|", "|---|---|---:|---:|---|"]
    lines += ["", "## 首轮实际Flow端点审计", "", "|比较|Top-1变化比例|共同准入行数|共同准入行变化比例|", "|---|---:|---:|---:|"]
    for label, m in mechanism.items():
        lines.append(f"|{label}|{m['top1_changed_all']:.3%}|{m['common_admitted_rows']}|{m['top1_changed_common_admitted']}|")
    lines += ["", "## 完整ODE循环MAE", "", "|组|队列|VO2|VCO2|VE|HR|SpO2|", "|---|---|---:|---:|---:|---:|---:|"]
    for g, m in metrics.items():
        for cohort in ("internal_non_cosmed", "external_shanghai_feike"):
            lines.append("|" + "|".join([g, cohort] + [str(m[cohort]["cycle_channels"][c]["mae"]) for c in CHANNELS]) + "|")
    lines += ["", "## 限制", "", "E的UOT仍参与源行准入；A-E同时改变端点来源和额外正则，不能称完全相同损失下的纯端点单因素比较。二因素各组支持行、优化步数可能不同，详细逐轮记录见results.json。", "",
              "必须综合恢复期和循环评价的负向结果；不能仅凭运动期优势宣称全面改善。端点变化不等于端点正确；单种子结果需复核。本报告不改动旧实验与专利。", ""]
    (suite / "CONCLUSION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(suite / "CONCLUSION.md"), "conclusion": conclusion}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, type=Path)
    summarize(parser.parse_args().suite)
