"""Paired three-seed fixed-candidate factorial report, including negative outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .run_dynamic_suite import STABILITY_SEEDS
from .summarize_dynamic import checkpoint_hash, paired_summary
from .summarize_stability import stability_summary, conclusion_for, CHANNELS
from .utils import atomic_json

CONTRASTS = (("A", "B"), ("C", "D"), ("A", "C"), ("B", "D"), ("E", "D"), ("A", "E"))


def summarize(suite):
    manifest = json.loads((suite / "suite.json").read_text())
    paths = {g["group"]: Path(g["run_dir"]) for g in manifest["groups"]}
    expected = {f"{g}_{s}" for s in STABILITY_SEEDS for g in "ABCDE"}
    if set(paths) != expected:
        raise ValueError("Expected all five groups across three seeds")
    arrays = {g: dict(np.load(p / "masked_challenge.npz")) for g, p in paths.items()}
    metrics = {g: json.loads((p / "metrics.json").read_text()) for g, p in paths.items()}
    audits, histories, candidates, priors = {}, {}, [], []
    for seed in STABILITY_SEEDS:
        initial = {g: checkpoint_hash(paths[f"{g}_{seed}"] / "checkpoints/self_flow.pt") for g in "ABCDE"}
        mechanisms = {}
        for a, b in CONTRASTS:
            p, q = [dict(np.load(paths[f"{g}_{seed}"] / "uot/flow_endpoint_plan_epoch_001.npz")) for g in (a, b)]
            common = p["supported"] & q["supported"]
            changed = p["target_indices"][:, 0] != q["target_indices"][:, 0]
            mechanisms[a + "-" + b] = {
                "top1_changed_all": float(changed.mean()),
                "common_supported_rows": int(common.sum()),
                "top1_changed_common_supported": float(changed[common].mean()) if common.any() else None,
                "top4_index_or_probability_changed": float(((p["target_indices"][:, :4] != q["target_indices"][:, :4]).any(1)
                    | (np.abs(p["probabilities"][:, :4] - q["probabilities"][:, :4]) > 1e-8).any(1)).mean())}
        audits[str(seed)] = {"initial_same": len(set(initial.values())) == 1,
                             "initial_hashes": initial, "mechanisms": mechanisms}
    for g, p in paths.items():
        records = [json.loads(x) for x in (p / "history.jsonl").read_text().splitlines() if x.strip()]
        histories[g] = [r for r in records if r["stage"] == "uot_flow_joint"]
        if len(histories[g]) != 20:
            raise ValueError(f"Incomplete joint training: {g}")
        plans = list((p / "uot").glob("plan_epoch_*.json"))
        if len(plans) != 4:
            raise ValueError(f"Missing plan updates: {g}")
        for f in plans:
            plan = json.loads(f.read_text())
            candidates.append(plan["candidate_sha256"])
            for field in ("marginal_audit", "flow_endpoint_marginal_audit", "ordinary_marginal_audit"):
                audit = plan[field]
                priors.append(audit["prior_sha256"])
                if audit["blocked_mass"] != 0:
                    raise ValueError(f"Blocked transport mass: {g}")
                balanced = field == "ordinary_marginal_audit" or (g[0] in "CD") or (g[0] == "E" and field == "flow_endpoint_marginal_audit")
                if balanced and max(audit["row_max_relative_residual"], audit["column_max_relative_residual"]) > .001:
                    raise ValueError(f"Unbalanced balanced-control: {g}")
    common_ok = len(set(candidates)) == len(set(priors)) == 1
    audit_ok = common_ok and all(a["initial_same"] for a in audits.values())
    if not audit_ok:
        raise ValueError("Candidate/prior/initial-state comparability failed")
    reference = arrays[f"A_{STABILITY_SEEDS[0]}"]
    tasks = {}
    for key in sorted(k[:-7] for k in reference if k.endswith("_errors")):
        for g, values in arrays.items():
            for suffix in ("_subjects", "_ids", "_counts"):
                if not np.array_equal(values[key + suffix], reference[key + suffix]):
                    raise ValueError(f"Unpaired evaluation: {g} {key}{suffix}")
        subjects = reference[key + "_subjects"]
        errors = {g: np.stack([arrays[f"{g}_{s}"][key + "_errors"] for s in STABILITY_SEEDS]) for g in "ABCDE"}
        comparisons = {}
        for new, old in CONTRASTS:
            a, b = errors[new], errors[old]
            comparisons[new + "-" + old] = {
                "gas_mean": stability_summary(a[:, :, :3].mean(2), b[:, :, :3].mean(2), subjects),
                "channels": {c: stability_summary(a[:, :, i], b[:, :, i], subjects) for i, c in enumerate(CHANNELS)},
                "per_seed": {str(s): paired_summary(a[i, :, :3].mean(1), b[i, :, :3].mean(1), subjects)
                             for i, s in enumerate(STABILITY_SEEDS)}}
        gas = {g: e[:, :, :3].mean(2) for g, e in errors.items()}
        interaction = stability_summary(gas["A"] - gas["B"], gas["C"] - gas["D"], subjects)
        interaction.pop("relative_reduction_percent", None)
        tasks[key] = {"comparisons": comparisons, "interaction_A_minus_B_minus_C_plus_D": interaction}
    primary = tasks["external_exercise_60s"]["comparisons"]["A-B"]["gas_mean"]
    conclusion = conclusion_for(primary, audit_ok)
    result = {"conclusion": conclusion, "audit_ok": audit_ok, "audits": audits,
              "candidate_sha256": candidates[0], "prior_sha256": priors[0],
              "primary": "external_exercise_60s A-B normalized gas MAE",
              "tasks": tasks, "full_metrics": metrics, "training": histories}
    atomic_json(suite / "results.json", result)
    lines = ["# 固定候选五组 × 三种子：完整结果", "", conclusion, "",
             "全部15次训练；近似辅助训练和最终RK4 16步。所有组使用候选覆盖诱导的相同可行边际先验，不与旧均匀先验结果混用。", "",
             "主要比较是外部运动期A-B。其他比较和交互均为探索性、未校正多重比较。A-E是使用方式比较，不是严格单因素。", "",
             "|任务|比较|受试者|新均值|对照均值|降低%|三个种子均降低|种子×受试者95%差值区间|",
             "|---|---|---:|---:|---:|---:|---|---|"]
    for key, task in tasks.items():
        for contrast, c in task["comparisons"].items():
            p = c["gas_mean"]
            lines.append(f"|{key}|{contrast}|{p['subjects']}|{p.get('new_mean')}|{p.get('old_mean')}|{p.get('relative_reduction_percent')}|{p['all_seeds_lower']}|{p['ci95']}|")
        p = task["interaction_A_minus_B_minus_C_plus_D"]
        lines += ["", f"{key} 交互差值 (A-B)-(C-D)：{p.get('difference')}，95%区间 {p['ci95']}。", ""]
    lines += ["", "## 全部种子（不选择性排除相反结果）", "", "|任务|比较|种子|降低%|受试者95%差值区间|", "|---|---|---|---:|---|"]
    for key, task in tasks.items():
        for contrast, c in task["comparisons"].items():
            for seed, p in c["per_seed"].items():
                lines.append(f"|{key}|{contrast}|{seed}|{p.get('relative_reduction_percent')}|{p['ci95']}|")
    lines += ["", "## 全部ODE常规评价", "", "|运行|队列|VO2循环MAE|VCO2|VE|HR|SpO2|", "|---|---|---:|---:|---:|---:|---:|"]
    for g, m in metrics.items():
        for cohort in ("internal_non_cosmed", "external_shanghai_feike"):
            lines.append("|" + "|".join([g, cohort] + [str(m[cohort]["cycle_channels"][c]["mae"]) for c in CHANNELS]) + "|")
    lines += ["", "COSMED有观测真值生成误差、全部生理/门控指标、逐通道遮蔽指标、训练步数和端点审计完整保存在results.json，不因负结果删除。", "",
              "密集平衡计划边际残差<=0.001，禁止位置质量为零；Top-16截断和Top-4监督不保留全局边际。", "",
              "支持筛选可能改变实际优化步数，不称等更新次数。三种子是不确定性的有限抽样；外部队列曾被评价，不是新盲测。没有配对COSMED真值，不证明患者级跨设备准确性或临床效果。", ""]
    (suite / "CONCLUSION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(suite / "CONCLUSION.md"), "conclusion": conclusion}, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=Path, required=True)
    summarize(p.parse_args().suite)
