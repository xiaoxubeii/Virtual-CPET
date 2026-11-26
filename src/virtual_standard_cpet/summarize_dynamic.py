"""Pre-specified paired subject-level summary for the dynamic-support exploration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .utils import atomic_json

CONTRASTS = [("S", "E"), ("D", "S"), ("SL", "S"), ("DL", "D"), ("DL", "S")]


def paired_summary(new, old, subjects, seed=20260908):
    valid = np.isfinite(new) & np.isfinite(old)
    subjects, new, old = subjects[valid], new[valid], old[valid]
    unique = np.unique(subjects)
    if not len(unique):
        return {"subjects": 0, "records": 0, "difference": None, "ci95": [None, None]}
    a = np.array([new[subjects == s].mean() for s in unique])
    b = np.array([old[subjects == s].mean() for s in unique])
    delta = a - b
    rng = np.random.default_rng(seed)
    bootstrap = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1)
    return {"subjects": len(unique), "records": int(valid.sum()), "new": float(a.mean()),
            "baseline": float(b.mean()), "difference": float(delta.mean()),
            "relative_reduction_percent": float(100 * (b.mean() - a.mean()) / b.mean()) if b.mean() else None,
            "ci95": np.quantile(bootstrap, [.025, .975]).tolist()}


def checkpoint_hash(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    digest = hashlib.sha256()
    for component in ("model", "ema_encoder"):
        for key, value in sorted(checkpoint[component].items()):
            digest.update((component + key + str(tuple(value.shape)) + str(value.dtype)).encode())
            digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def summarize(suite: Path):
    manifest = json.loads((suite / "suite.json").read_text())
    groups = {g["group"]: Path(g["run_dir"]) for g in manifest["groups"]}
    arrays = {g: dict(np.load(path / "masked_challenge.npz")) for g, path in groups.items()}
    metrics = {g: json.loads((path / "metrics.json").read_text()) for g, path in groups.items()}
    candidates, initial, histories = {}, {}, {}
    for g, path in groups.items():
        candidates[g] = [json.loads(p.read_text())["candidate_sha256"] for p in sorted((path / "uot").glob("plan_epoch_*.json"))]
        initial[g] = checkpoint_hash(path / "checkpoints/self_flow.pt")
        histories[g] = [json.loads(s) for s in (path / "history.jsonl").read_text().splitlines() if s.strip()]
    candidate_same = len({h for values in candidates.values() for h in values}) == 1
    initial_same = len(set(initial.values())) == 1
    keys = sorted(k[:-7] for k in arrays["S"] if k.endswith("_errors"))
    challenges = {}
    for key in keys:
        for g in groups:
            for suffix in ("_ids", "_subjects", "_counts"):
                if not np.array_equal(arrays[g][key + suffix], arrays["S"][key + suffix]):
                    raise ValueError(f"Nonpaired challenge selection: {g} {key}{suffix}")
        comparisons = {}
        for new, old in CONTRASTS:
            # Requiring all three gas channels avoids changing primary-channel mix.
            a, b = arrays[new][key + "_errors"], arrays[old][key + "_errors"]
            subjects = arrays[new][key + "_subjects"]
            comparisons[new + "-" + old] = {
                "gas_mean": paired_summary(a[:, :3].mean(axis=1), b[:, :3].mean(axis=1), subjects),
                "channels": {c: paired_summary(a[:, i], b[:, i], subjects)
                             for i, c in enumerate(["VO2", "VCO2", "VE", "HR", "SpO2"])}}
        # Difference of differences: local-support effect with vs without dynamic cost.
        a = arrays["DL"][key + "_errors"][:, :3].mean(axis=1) - arrays["D"][key + "_errors"][:, :3].mean(axis=1)
        b = arrays["SL"][key + "_errors"][:, :3].mean(axis=1) - arrays["S"][key + "_errors"][:, :3].mean(axis=1)
        interaction = paired_summary(a, b, arrays["S"][key + "_subjects"])
        interaction.pop("relative_reduction_percent", None)
        challenges[key] = {"comparisons": comparisons, "interaction_local_by_dynamic": interaction}
    mechanism = {}
    for new, old in [("S", "E"), ("D", "S")]:
        a = dict(np.load(groups[new] / "uot/plan_epoch_001.npz"))
        b = dict(np.load(groups[old] / "uot/plan_epoch_001.npz"))
        common = a["supported"] & b["supported"]
        changed = a["target_indices"][:, 0] != b["target_indices"][:, 0]
        mechanism[new + "-" + old] = {
            "same_initial_encoder_and_flow": initial_same, "same_candidates": candidate_same,
            "top1_changed_all": float(changed.mean()), "common_supported_rows": int(common.sum()),
            "top1_changed_common_supported": float(changed[common].mean()) if common.any() else None,
            "new_support": float(a["supported"].mean()), "baseline_support": float(b["supported"].mean())}
    primary = challenges["external_exercise_60s"]["comparisons"]["DL-S"]["gas_mean"]
    if primary["subjects"] < 2:
        conclusion = "主要终点有效受试者不足，不能判定。"
    elif primary["ci95"][1] < 0:
        conclusion = "在本次单一种子外部源设备遮蔽预测中，组合方案较原摘要CPET-UOT误差降低；该结果仍需多种子复核，不能解释为跨设备真值精度或临床效果。"
    elif primary["ci95"][0] > 0:
        conclusion = "本次主要终点显示组合方案误差增加，不支持将该增强方案作为有效性提升证据。"
    else:
        conclusion = "本次主要终点的受试者配对差值区间跨零，尚无清晰证据证明组合增强优于原摘要CPET-UOT。"
    if not (candidate_same and initial_same):
        conclusion += " 初始权重或候选一致性检查未通过，不能宣称严格单因素端点审计。"
    results = {"scope": "Single training seed; patient bootstrap captures test-sample uncertainty, not training-seed uncertainty; no paired cross-device truth",
               "primary": "external_exercise_60s DL-S mean normalized VO2/VCO2/VE MAE, subject equal weight",
               "conclusion": conclusion, "candidates_identical": candidate_same,
               "initial_checkpoints_identical": initial_same, "initial_sha256": initial,
               "mechanism": mechanism, "challenges": challenges,
               "training_last_joint": {g: [r for r in h if r["stage"] == "uot_flow_joint"][-1] for g, h in histories.items()},
               "full_metrics": metrics}
    atomic_json(suite / "results.json", results)
    lines = ["# 动态CPET-UOT与局部支持监督：实际实验结论", "", conclusion, "",
             "五组全量训练，单一种子20260828，固定候选；5轮预训练+3轮自Flow+20轮联合训练。训练辅助项为近似路径，最终生成采用RK4 16步。", "",
             "E=欧氏UOT；S=原摘要CPET-UOT；D=动态CPET-UOT；SL=S+局部支持；DL=D+局部支持。", "",
             f"初始权重一致：{initial_same}；所有更新候选一致：{candidate_same}。", "",
             "## 主要与次要遮蔽预测结果", "",
             "主要终点预指定为外部队列运动期60秒遮蔽预测DL对S，其余为探索性对照。误差由真实被遮蔽的观测值计算；不是患者跨设备转换真值。百分比正值表示误差降低，负值表示变差。CI为2000次受试者级bootstrap，未校正多重比较，也不包含训练种子波动。", "",
             "|队列/任务|比较|受试者数|气体三通道误差降低%|差值95%区间（新-对照）|", "|---|---|---:|---:|---|"]
    for key, result in challenges.items():
        for label, comparison in result["comparisons"].items():
            p = comparison["gas_mean"]
            reduction = p.get("relative_reduction_percent")
            ci = p["ci95"]
            lines.append(f"|{key}|{label}|{p['subjects']}|{reduction:.2f}|[{ci[0]:.5f}, {ci[1]:.5f}]|" if reduction is not None else f"|{key}|{label}|0|不可判定|无|")
    lines += ["", "## 同状态、同候选的端点审计", "", "|比较|Top-1变化比例（全体）|共同支持行数|Top-1变化比例（共同支持）|", "|---|---:|---:|---:|"]
    for label, values in mechanism.items():
        lines.append(f"|{label}|{values['top1_changed_all']:.3%}|{values['common_supported_rows']}|{values['top1_changed_common_supported']}|")
    lines += ["", "端点变化证明代价进入生成监督的机制，不单独证明生成质量改善。后续轮次编码器已分化，不再称严格单因素反事实。", "",
              "## 完整ODE循环误差（次要非配对证据）", "", "|组|队列|VO2 MAE|VCO2 MAE|VE MAE|HR MAE|SpO2 MAE|", "|---|---|---:|---:|---:|---:|---:|"]
    for g, m in metrics.items():
        for cohort in ("internal_non_cosmed", "external_shanghai_feike"):
            values = [m[cohort]["cycle_channels"][c]["mae"] for c in ["VO2", "VCO2", "VE", "HR", "SpO2"]]
            lines.append("|" + "|".join([g, cohort] + [f"{v:.4f}" if v is not None else "NA" for v in values]) + "|")
    lines += ["", "## 证据边界", "", "- 动态响应系数不是临床因果效应或测得的真实滞后时间。", "- 局部支持只限制主Flow监督，不合成或拼接不存在的恢复期真值；缺恢复记录不进入相应真实点误差。", "- 新增特征和局部掩码是否有益分别看D-S、SL-S和DL-D；不能仅以DL-S胜出认定两者均有效。", "- 完整逐通道、交互项、支持覆盖和验证指标见results.json；本报告不替换旧实验或专利中的结果。", ""]
    (suite / "CONCLUSION.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(suite / "CONCLUSION.md"), "conclusion": conclusion}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    summarize(parser.parse_args().suite)
