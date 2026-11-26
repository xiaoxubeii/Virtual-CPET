"""Fixed three-seed CPET versus Euclidean comparison; retain unfavorable outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from .run_dynamic_suite import STABILITY_SEEDS
from .summarize_dynamic import checkpoint_hash, paired_summary
from .utils import atomic_json

CHANNELS = ["VO2", "VCO2", "VE", "HR", "SpO2"]


def stability_summary(new, old, subjects):
    """Input: seed x record. Crossed bootstrap keeps the same patients across seeds."""
    valid = (np.isfinite(new) & np.isfinite(old)).all(axis=0)
    subjects, new, old = subjects[valid], new[:, valid], old[:, valid]
    unique = np.unique(subjects)
    if not len(unique):
        return {"subjects": 0, "ci95": [None, None], "all_seeds_lower": False}
    a = np.stack([new[:, subjects == s].mean(axis=1) for s in unique], axis=1)
    b = np.stack([old[:, subjects == s].mean(axis=1) for s in unique], axis=1)
    d = a - b
    rng = np.random.default_rng(20260909)
    seeds = rng.integers(len(a), size=(2000, len(a)))
    patients = rng.integers(len(unique), size=(2000, len(unique)))
    bootstrap = d[seeds[:, :, None], patients[:, None, :]].mean(axis=(1, 2))
    per_seed = d.mean(axis=1)
    return {"subjects": len(unique), "records": int(valid.sum()), "seeds": len(a),
            "new_mean": float(a.mean()), "old_mean": float(b.mean()),
            "new_seed_sd": float(a.mean(1).std(ddof=1)), "old_seed_sd": float(b.mean(1).std(ddof=1)),
            "difference": float(d.mean()), "difference_seed_sd": float(per_seed.std(ddof=1)),
            "relative_reduction_percent": float(100 * (b.mean() - a.mean()) / b.mean()) if b.mean() else None,
            "per_seed_differences": per_seed.tolist(), "all_seeds_lower": bool((per_seed < 0).all()),
            "ci95": np.quantile(bootstrap, [.025, .975]).tolist()}


def conclusion_for(primary, audit_ok):
    if primary["subjects"] < 2:
        text = "主要任务有效受试者不足，不能判定。"
    elif primary["all_seeds_lower"] and primary["ci95"][1] < 0:
        text = "本轮三个新种子在预指定外部运动期遮蔽任务中均支持原CPET-UOT较欧氏UOT误差降低；联合重采样区间不跨零。仅限此任务、数据和三个种子，不表示全面优越。"
    elif primary["ci95"][0] > 0:
        text = "本轮主要任务的原CPET-UOT平均误差更高，不支持其优于欧氏UOT。"
    else:
        text = "本轮主要任务未满足三种子一致改善且联合区间不跨零的判据，CPET-UOT稳定优势尚不明确。"
    if not audit_ok:
        text += " 初始状态或候选一致性检查未通过，因果归因受限。"
    return text


def summarize(suite):
    manifest = json.loads((suite / "suite.json").read_text())
    paths = {g["group"]: Path(g["run_dir"]) for g in manifest["groups"]}
    arrays = {g: dict(np.load(p / "masked_challenge.npz")) for g, p in paths.items()}
    metrics = {g: json.loads((p / "metrics.json").read_text()) for g, p in paths.items()}
    audits, histories = {}, {}
    for seed in STABILITY_SEEDS:
        pair = [f"{method}_{seed}" for method in ("CPET", "EUCLID")]
        initial = [checkpoint_hash(paths[g] / "checkpoints/self_flow.pt") for g in pair]
        hashes = [json.loads(f.read_text())["candidate_sha256"] for g in pair for f in (paths[g] / "uot").glob("plan_epoch_*.json")]
        plans = [dict(np.load(paths[g] / "uot/flow_endpoint_plan_epoch_001.npz")) for g in pair]
        audits[str(seed)] = {"initial_same": initial[0] == initial[1], "initial_hashes": initial,
            "candidates_same": bool(hashes) and len(set(hashes)) == 1,
            "top1_changed_all": float((plans[0]["target_indices"][:, 0] != plans[1]["target_indices"][:, 0]).mean())}
    for g, p in paths.items():
        histories[g] = [json.loads(l) for l in (p / "history.jsonl").read_text().splitlines() if l.strip()]
    reference = arrays[f"CPET_{STABILITY_SEEDS[0]}"]
    tasks = {}
    for key in sorted(k[:-7] for k in reference if k.endswith("_errors")):
        for g, values in arrays.items():
            for suffix in ("_subjects", "_ids", "_counts"):
                if not np.array_equal(values[key + suffix], reference[key + suffix]):
                    raise ValueError(f"Unpaired evaluation: {g} {key} {suffix}")
        subjects = reference[key + "_subjects"]
        a = np.stack([arrays[f"CPET_{s}"][key + "_errors"] for s in STABILITY_SEEDS])
        b = np.stack([arrays[f"EUCLID_{s}"][key + "_errors"] for s in STABILITY_SEEDS])
        tasks[key] = {"gas_mean": stability_summary(a[:, :, :3].mean(2), b[:, :, :3].mean(2), subjects),
            "channels": {c: stability_summary(a[:, :, i], b[:, :, i], subjects) for i, c in enumerate(CHANNELS)},
            "per_seed": {str(s): paired_summary(a[i, :, :3].mean(1), b[i, :, :3].mean(1), subjects)
                         for i, s in enumerate(STABILITY_SEEDS)}}
    conclusion = conclusion_for(tasks["external_exercise_60s"]["gas_mean"],
                                all(a["initial_same"] and a["candidates_same"] for a in audits.values()))
    result = {"conclusion": conclusion, "primary": "external_exercise_60s CPET-EUCLID normalized gas MAE",
              "audits": audits, "tasks": tasks, "full_metrics": metrics,
              "training": {g: [r for r in h if r["stage"] == "uot_flow_joint"] for g, h in histories.items()}}
    atomic_json(suite / "results.json", result)
    lines = ["# 原CPET-UOT对欧氏UOT：三新种子总体结论", "", conclusion, "",
             "固定候选和数据划分，两组均非平衡且直接决定Flow端点，不加动态响应或局部支持增强。种子20260909/20260910/20260911。全量训练5+3+20轮，辅助路径近似，最终RK4 16步评价。", "",
             "## 三种子综合遮蔽预测", "", "正值为CPET误差降低；联合区间交叉重采样种子和受试者。主要任务为external_exercise_60s，其余探索性、未校正多重比较。三个种子是小规模稳定性检查，不是普遍性证明。", "",
             "|任务|受试者|CPET均值±种子SD|欧氏均值±种子SD|误差降低%|三个种子均降低|差值联合95%区间|", "|---|---:|---|---|---:|---|---|"]
    for key, task in tasks.items():
        p = task["gas_mean"]
        if p["subjects"]:
            lines.append(f"|{key}|{p['subjects']}|{p['new_mean']:.5f}±{p['new_seed_sd']:.5f}|{p['old_mean']:.5f}±{p['old_seed_sd']:.5f}|{p['relative_reduction_percent']:.2f}|{p['all_seeds_lower']}|{p['ci95']}|")
        else:
            lines.append(f"|{key}|0|NA|NA|NA|False|NA|")
    lines += ["", "## 各种子结果（包含相反结果）", "", "|任务|种子|误差降低%|受试者配对差值95%区间|", "|---|---|---:|---|"]
    for key, task in tasks.items():
        for seed, p in task["per_seed"].items():
            lines.append(f"|{key}|{seed}|{p.get('relative_reduction_percent')}|{p['ci95']}|")
    lines += ["", "## 完整ODE循环MAE", "", "|运行|队列|VO2|VCO2|VE|HR|SpO2|", "|---|---|---:|---:|---:|---:|---:|"]
    for g, m in metrics.items():
        for cohort in ("internal_non_cosmed", "external_shanghai_feike"):
            lines.append("|" + "|".join([g, cohort] + [str(m[cohort]["cycle_channels"][c]["mae"]) for c in CHANNELS]) + "|")
    lines += ["", "## 范围与限制", "", "逐种子初始模型/EMA与候选审计、首轮端点变化、逐轮优化步数与退出、全部五通道结果及完整物理/门控指标见results.json。UOT支持行引起实际优化步数差异；不称等更新次数的纯端点位置比较。", "",
              "若运动期改善而恢复/循环或其他通道退化，只能称任务特异收益。种子平均误差不是预测曲线集成。外部数据曾用于既往评价，本轮不算全新盲测。没有配对COSMED真值，不证明跨设备真实性或临床效果；不修改旧运行和专利。", ""]
    (suite / "CONCLUSION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(suite / "CONCLUSION.md"), "conclusion": conclusion}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, type=Path)
    summarize(parser.parse_args().suite)
