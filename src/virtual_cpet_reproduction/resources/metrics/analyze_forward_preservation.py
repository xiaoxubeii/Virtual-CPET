"""Post-hoc local diagnostics of accepted forward curves; no model inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_write(path, rows):
    if not rows:
        raise ValueError("No diagnostic rows")
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def correlation(a, b, ranked=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) <= 1.e-10 or np.ptp(b) <= 1.e-10:
        return None
    return float(spearmanr(a, b).statistic if ranked else np.corrcoef(a, b)[0, 1])


def association(anchor, generated, controls):
    """Rank and agreement are deliberately separate, with explicit denominators."""
    anchor, generated, controls = map(np.asarray, (anchor, generated, controls))
    if anchor.ndim != 1 or generated.shape != anchor.shape or controls.ndim != 2 or len(controls) != len(anchor):
        raise ValueError("Feature/control alignment mismatch")
    valid = np.isfinite(anchor) & np.isfinite(generated)
    a, b = anchor[valid].astype(float), generated[valid].astype(float)
    delta = b - a
    result = {"n": int(valid.sum()), "anchor_mean": float(a.mean()) if len(a) else None,
              "generated_mean": float(b.mean()) if len(b) else None,
              "mean_shift": float(delta.mean()) if len(a) else None,
              "mean_absolute_change": float(np.abs(delta).mean()) if len(a) else None,
              "spearman": correlation(a, b, True), "pearson": correlation(a, b),
              "sd_ratio": float(np.std(b, ddof=1) / np.std(a, ddof=1)) if len(a) > 1 and np.std(a, ddof=1) > 1.e-10 else None,
              "control_complete_n": 0, "control_design_rank": None, "residual_pearson": None}
    complete = valid & np.isfinite(controls).all(1)
    result["control_complete_n"] = int(complete.sum())
    if complete.sum() >= 3:
        x = controls[complete].astype(float)
        scale = x.std(0)
        x = (x - x.mean(0)) / np.where(scale > 1.e-10, scale, 1.)
        design = np.column_stack((np.ones(len(x)), x))
        rank = int(np.linalg.matrix_rank(design))
        result["control_design_rank"] = rank
        if len(x) >= rank + 3:
            values = np.column_stack((anchor[complete], generated[complete])).astype(float)
            residuals = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
            result["residual_pearson"] = correlation(residuals[:, 0], residuals[:, 1])
    return result


def channel_changes(anchor, generated, support, seq, phase, channels, selection):
    if anchor.shape != generated.shape or support.shape != anchor.shape or seq.shape != anchor.shape[:2] or phase.shape != seq.shape:
        raise ValueError("Forward curve/mask alignment mismatch")
    if np.any(support & (~np.isfinite(anchor) | ~np.isfinite(generated))):
        raise ValueError("Nonfinite supported forward value")
    out = []
    for scope in ("all_phases", "phase1"):
        rows = seq[selection] & ((phase[selection] == 1) if scope == "phase1" else True)
        mask = support[selection] & rows[..., None]
        diff = np.abs(generated[selection].astype(float) - anchor[selection].astype(float))
        for c, name in enumerate(channels):
            valid = mask[..., c]
            count = int(valid.sum())
            out.append({"phase_scope": scope, "channel": name, "supported_points": count,
                        "examinations_with_support": int(valid.any(1).sum()),
                        "candidate_query_rows": int(rows.sum()),
                        "normalized_absolute_change": float(diff[..., c][valid].mean()) if count else None})
    return out


def curve_features(y, mask, phase, seq, load, channels, endpoint_matrix, endpoint_names):
    """Use frozen clinical summaries; new per-channel features are descriptive."""
    if y.shape != mask.shape or phase.shape != y.shape[:2] or seq.shape != phase.shape or load.shape != phase.shape:
        raise ValueError("Feature source alignment mismatch")
    if np.any(mask & seq[..., None] & ~np.isfinite(y)):
        raise ValueError("Nonfinite observed curve")
    result = {"native_" + name: values for name, values in zip(endpoint_names, endpoint_matrix(y, mask, phase, seq).T, strict=True)}
    good = mask & seq[..., None] & (phase == 1)[..., None] & np.isfinite(y)
    counts = good.sum(1)
    means = np.divide(np.where(good, y, 0.).sum(1), counts, out=np.full(counts.shape, np.nan), where=counts > 0)
    x = np.broadcast_to(load[..., None], y.shape)
    paired = good & np.isfinite(x)
    n = paired.sum(1)
    mx = np.divide(np.where(paired, x, 0.).sum(1), n, out=np.zeros(n.shape), where=n > 0)
    my = np.divide(np.where(paired, y, 0.).sum(1), n, out=np.zeros(n.shape), where=n > 0)
    xx, yy = x - mx[:, None], y - my[:, None]
    denominator = np.where(paired, xx ** 2, 0.).sum(1)
    numerator = np.where(paired, xx * yy, 0.).sum(1)
    slopes = np.divide(numerator, denominator, out=np.full(n.shape, np.nan), where=(n >= 3) & (denominator > 1.e-8))
    windows = np.lib.stride_tricks.sliding_window_view(y, 3, axis=1).mean(-1)
    valid_windows = np.lib.stride_tricks.sliding_window_view(good, 3, axis=1).all(-1)
    peaks = np.where(valid_windows, windows, -np.inf).max(1)
    peaks[~valid_windows.any(1)] = np.nan
    for c, name in enumerate(channels):
        result["exercise_mean_" + name] = means[:, c]
        result["exercise_load_slope_" + name] = slopes[:, c]
        result["exercise_peak30s_" + name] = peaks[:, c]
    return result


def validate_saved(z, expected_ids, dataset, phase, seq):
    if len(set(z["exam_ids"].tolist())) != len(expected_ids) or not np.array_equal(z["exam_ids"], expected_ids):
        raise ValueError("Forward examination membership/order differs")
    checks = (("target", dataset.y), ("mask", dataset.records.y_mask & dataset.records.seq_mask[..., None]),
              ("phase", dataset.records.phase), ("seq", dataset.records.seq_mask),
              ("query_phase", phase), ("query_seq", seq))
    for name, expected in checks:
        if not np.array_equal(z[name], expected):
            raise ValueError(f"Saved {name} differs from frozen reader/query")
    if z["forward"].shape != dataset.y.shape:
        raise ValueError("Missing/misaligned forward prediction")


def verify_inputs(root):
    final = json.loads((root / "FINAL_ACCEPTANCE.json").read_text())
    if not final["results_verified"]:
        raise ValueError("Original study was not accepted")
    for name, expected in final["files"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Accepted report binding differs: {name}")
    bindings = json.loads((root / "LOCAL_INPUT_BINDINGS.json").read_text())["inputs"]
    for item in bindings:
        if digest(item["local_path"]) != item["sha256"]:
            raise ValueError("Frozen study input changed")
    if digest(root / "collected_r3/evidence.tar.gz") != final["evidence_archive_sha256"]:
        raise ValueError("Collected archive changed")
    return {x["local_path"]: {"sha256": x["sha256"]} for x in bindings}


def run(root, output):
    if output.exists():
        raise FileExistsError("Use a fresh analysis output directory")
    bindings = verify_inputs(root)
    frozen = root / "deploy_r3"
    sys.path.insert(0, str(frozen / "src"))
    sys.path.insert(0, str(frozen / "analysis"))
    os.environ["VIRTUAL_CPET_CODE_ROOT"] = str(frozen / "src")
    import torch
    from virtual_standard_cpet.config import load_config
    from virtual_standard_cpet.data import CPETTensorDataset, NormalizationStats, load_h5_split, make_standard_query
    from virtual_standard_cpet.evaluate import _batch
    from virtual_standard_cpet.patent import query_support_mask
    from evaluate_generalization_extension import ENDPOINTS, endpoint_matrix
    torch.set_num_threads(2)
    for name, module in list(sys.modules.items()):
        if name.startswith("virtual_standard_cpet") and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(frozen / "src"):
                raise ValueError("Frozen package import escaped")
    cfg = load_config(frozen / "native_config.yaml")
    stats = NormalizationStats.load(frozen / "normalization.json")
    plan = json.loads((frozen / "PLAN.json").read_text())
    transfer = json.loads((root / "LOCAL_TRANSFER.json").read_text())["data"]
    local_paths = {Path(x["path"]).name: x["local_path"] for x in transfer}
    inventory = json.loads((root / "collected_r3/ARTIFACT_INVENTORY.json").read_text())
    receipt = json.loads((root / "collected_r3/COLLECTION_RECEIPT.json").read_text())
    if digest(root / "collected_r3/ARTIFACT_INVENTORY.json") != receipt["files"]["ARTIFACT_INVENTORY.json"]["sha256"]:
        raise ValueError("Scientific inventory binding differs")
    evidence = root / "collected_r3/private_evidence"
    methods = [("anchor_only", plan["seeds"][0])] + [(m, s) for m in ("cyclegan", "direct", "ode") for s in plan["seeds"]]
    differences, features, source_comparisons, protocols, checks, npz_bindings = [], [], [], [], [], {}
    for route, data_key, split in (("internal_source_cycle", "internal_h5", "val"), ("external_source_cycle", "external_h5", "test")):
        path = Path(local_paths[Path(plan["data"][data_key]["path"]).name])
        records = load_h5_split(path, split, cfg.data)
        records = records.subset(records.source_indices())
        dataset = CPETTensorDataset(records, stats)
        ids = records.exam_ids.astype(str)
        qload, qphase, qseq = make_standard_query(records, stats, np.arange(len(records)), cfg.data.max_steps)
        phase, seq = qphase.numpy(), qseq.numpy()
        load = qload.numpy()[..., 0] * stats.load_std + stats.load_mean
        support_parts = []
        for start in range(0, len(records), 64):
            end = min(start + 64, len(records))
            source = _batch(dataset, np.arange(start, end), torch.device("cpu"))
            query = {"load": qload[start:end], "phase": qphase[start:end], "seq_mask": qseq[start:end],
                     "y_mask": qseq[start:end, :, None].expand(-1, -1, len(cfg.data.channels))}
            support_parts.append(query_support_mask(source, query).numpy())
        support = np.concatenate(support_parts)
        peak_load = np.where(seq & (phase == 1), load, -np.inf).max(1)
        source_peak_load = np.where(records.seq_mask, records.load[..., 0], -np.inf).max(1)
        centres = np.asarray([records.centers[int(c)] if np.issubdtype(records.center.dtype, np.number) else str(c) for c in records.center])
        center_names = sorted(set(centres.tolist()))
        center_dummies = np.column_stack([centres == name for name in center_names[1:]]) if len(center_names) > 1 else np.empty((len(centres), 0))
        controls = np.column_stack((peak_load, records.static, center_dummies))
        scopes = [("pooled", np.ones(len(records), bool))] + [(name, centres == name) for name in center_names]
        def load_saved(method, seed):
            relative = f"evaluation/{method}_{seed}/{route}.npz"
            p = evidence / relative
            if digest(p) != inventory[relative]["sha256"]:
                raise ValueError("Forward archive differs")
            npz_bindings[str(p)] = inventory[relative]
            with np.load(p, allow_pickle=False) as z:
                validate_saved(z, ids, dataset, phase, seq)
                return z["forward"].copy()
        anchor = load_saved("anchor_only", plan["seeds"][0])
        mean, std = np.asarray(stats.y_mean), np.asarray(stats.y_std)
        anchor_features = curve_features(anchor * std + mean, support, phase, seq, load, cfg.data.channels, endpoint_matrix, ENDPOINTS)
        source_features = curve_features(records.y, records.y_mask, records.phase, records.seq_mask, records.load[..., 0], cfg.data.channels, endpoint_matrix, ENDPOINTS)
        for scope, selected in scopes:
            protocols.append({"route": route, "centre_scope": scope, "examinations": int(selected.sum()),
                "query_peak_load_median_w": float(np.median(peak_load[selected])),
                "source_peak_load_median_w": float(np.median(source_peak_load[selected])),
                "ramp_end_cap_w": float(stats.target_load_p95),
                "source_peaks_below_12_5w": int((source_peak_load[selected] < 12.5).sum()),
                "query_exercise_rows_median": float(np.median((seq & (phase == 1)).sum(1)[selected])),
                "source_exercise_rows_median": float(np.median((records.seq_mask & (records.phase == 1)).sum(1)[selected])),
                "support_fraction_all_channels": float(support[selected].sum() / (seq[selected].sum() * len(cfg.data.channels)))})
            for name in anchor_features:
                source_comparisons.append(dict(route=route, centre_scope=scope, feature=name,
                    **association(source_features[name][selected], anchor_features[name][selected], controls[selected])))
        for method, seed in methods:
            generated = anchor if method == "anchor_only" else load_saved(method, seed)
            current = anchor_features if method == "anchor_only" else curve_features(generated * std + mean, support, phase, seq, load, cfg.data.channels, endpoint_matrix, ENDPOINTS)
            for scope, selected in scopes:
                common = {"route": route, "method": method, "seed": seed, "centre_scope": scope}
                for item in channel_changes(anchor, generated, support, seq, phase, cfg.data.channels, selected):
                    differences.append(dict(common, **item))
                for name in anchor_features:
                    features.append(dict(common, feature=name, **association(anchor_features[name][selected], current[name][selected], controls[selected])))
            checks.append({"route": route, "method": method, "seed": seed, "examinations": len(ids),
                           "supported_cells": int(support.sum()), "membership_masks_query_reconstructed": True})
    output.mkdir()
    csv_write(output / "channel_anchor_deviation.csv", differences)
    csv_write(output / "feature_anchor_association.csv", features)
    csv_write(output / "source_vs_query_anchor.csv", source_comparisons)
    csv_write(output / "protocol_summary.csv", protocols)
    json_write(output / "ACCEPTANCE.json", {"passed": True, "routes_checked": len(checks), "checks": checks,
        "frozen_input_count": len(bindings), "ground_truth_cross_device_pairs": 0,
        "query_template_frozen": stats.standard_query is not None,
        "support_semantics": "Frozen same-phase per-channel closed workload range; not proof of observations at every inner point",
        "scope": "post-hoc forward descriptive diagnostics; no training, inference, selection or manuscript edits"})
    write_report(output, differences, features, protocols)
    binds = {**bindings, **npz_bindings}
    for p in [Path(__file__), root / "FORWARD_ANALYSIS_PLAN.zh.md", root / "test_forward_preservation.py", root / "forward_tests.xml", root / "FINAL_ACCEPTANCE.json",
              root / "LOCAL_ACCEPTANCE.json", root / "LOCAL_INPUT_BINDINGS.json", root / "collected_r3/ARTIFACT_INVENTORY.json",
              *sorted(output.iterdir())]:
        binds[str(p)] = {"sha256": digest(p), "bytes": p.stat().st_size}
    json_write(output / "ANALYSIS_MANIFEST.json", {"files": binds, "numpy_version": np.__version__,
        "selected_endpoint_definition": "Frozen endpoint_matrix; native VO2peak uses phases1/2, three consecutive valid 10s rows",
        "raw_records_or_patient_identifiers_exported": False})


def write_report(output, differences, features, protocols):
    text = ["# 前向生成的源信息诊断", "", "事后探索性分析。anchor 是相同查询方案下的源投影，不是同患者跨设备真值。未重新训练、推理或修改论文。", "",
        "## 查询方案", "", "实际使用后备查询方案，递增段末端为 min(源最大功率×0.8,训练集功率上限)，并有10W热身。因此原检查与生成检查峰值不应直接按同方案误差解释。", "",
        "|队列|例数|源峰值功率中位数 W|查询峰值功率中位数 W|源／查询运动行数中位数|", "|---|---:|---:|---:|---:|"]
    for p in protocols:
        if p["centre_scope"] == "pooled":
            text.append(f"|{p['route']}|{p['examinations']}|{p['source_peak_load_median_w']:.1f}|{p['query_peak_load_median_w']:.1f}|{p['source_exercise_rows_median']:.0f}/{p['query_exercise_rows_median']:.0f}|")
    for route in ("internal_source_cycle", "external_source_cycle"):
        text += ["", f"## {route}", "", "各数值为固定种子的描述性均值；anchor仅一次。保留原种子结果，不根据本诊断选模。", "",
            "|方法|阶段1三气体相对anchor偏离（训练SD单位）|峰值排序相关|控制条件后的峰值残差相关|峰值SD比|峰值绝对变化 mL/min|", "|---|---:|---:|---:|---:|---:|"]
        def avg(values):
            valid = [v for v in values if v is not None and math.isfinite(v)]
            return f"{np.mean(valid):.4f}" if valid else "不可计算"
        for method in ("anchor_only", "cyclegan", "direct", "ode"):
            rows = [r for r in differences if r["route"] == route and r["method"] == method and r["centre_scope"] == "pooled" and r["phase_scope"] == "phase1" and r["channel"] in ("VO2", "VCO2", "VE")]
            values = [r for r in features if r["route"] == route and r["method"] == method and r["centre_scope"] == "pooled" and r["feature"] == "native_VO2peak"]
            text.append("|" + "|".join([method, avg([r["normalized_absolute_change"] for r in rows]),
                *[avg([r[k] for r in values]) for k in ("spearman", "residual_pearson", "sd_ratio", "mean_absolute_change")]]) + "|")
    text += ["", "## 解释边界", "",
        "排序相关仅描述检查间排序，不能替代一致性。偏离较小不等于参考设备更准确，偏离较大也不自动等于生理信息被错误删除。",
        "残差相关线性控制查询峰值功率、四项原始静态输入和中心，完整控制项不足时只报告相应有效分母；它不是因果效果或独立验证。",
        "标准差比用于提示检查间变异的压缩或放大，不是保真合格阈值。没有预设临床可接受界值，也没有同患者换设备的配对真值。",
        "本报告复用原五项摘要定义。native_VO2peak 是阶段1/2中连续三个有效点平均的最大值，不等同于设备原始摘要或严格仅运动期峰值。新增 exercise_peak30s_* 仅限阶段1，另列CSV，不覆盖旧指标。",
        "源支持是同阶段观测功率的闭区间，不是逐点真实测量支持。所有方法在同一支持上比较，不新增插值、不筛掉不利结果。",
        "本诊断与原参考分布MMD分别回答不同问题，不能组合成未经预设权重的综合排名。MMD也不直接证明设备校正或临床可互换性。",
        "详细分母、中心和种子见各CSV；校验与来源见 ACCEPTANCE.json、ANALYSIS_MANIFEST.json。"]
    (output / "REPORT.zh.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.study.resolve(), arguments.output.resolve())
