"""Frozen-protocol repeated device holdouts and paired descriptive comparisons."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from multiview_experiment import (
    ExperimentConfig, probability_metrics, sha256_file, write_json,
)

DEFAULT_SEEDS = tuple(range(10)) + (42,)
MODEL_COLUMNS = {
    "envelope_rf": "p_envelope", "spectrum_rf": "p_spectrum",
    "full_stacking": "p_full", "judge_two": "p_judge_two",
    "judge_three": "p_judge_three",
}
METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc",
           "average_precision", "brier", "log_loss", "fn", "fp")
LOWER_IS_BETTER = {"brier", "log_loss", "fn", "fp"}


def checked_seeds(seeds):
    seeds = list(seeds)
    if len(seeds) < 2 or any(not isinstance(seed, int) or seed < 0 or seed >= 2**32 for seed in seeds):
        raise ValueError("Provide at least two integer seeds in [0, 2**32)")
    if len(seeds) != len(set(seeds)):
        raise ValueError("Repeated seeds cannot be counted as independent repetitions")
    return seeds


def summarize_metrics(rows: pd.DataFrame, expected_seeds):
    """Equal weight per seed, sample SD; comparisons always paired by seed."""
    seeds = checked_seeds(expected_seeds)
    if rows.duplicated(["seed", "model"]).any():
        raise ValueError("Duplicate model/seed result")
    if set(rows["model"]) != set(MODEL_COLUMNS):
        raise ValueError("Incomplete model results")
    for name, subset in rows.groupby("model"):
        if set(subset["seed"]) != set(seeds):
            raise ValueError(f"Incomplete seed results for {name}")
    if not np.isfinite(rows[list(METRICS)].to_numpy(float)).all():
        raise ValueError("Nonfinite multi-seed metrics")
    summaries = []
    for model in MODEL_COLUMNS:
        subset = rows[rows["model"] == model]
        for metric in METRICS:
            values = subset[metric].to_numpy(float)
            summaries.append({"model": model, "metric": metric, "seeds": len(values),
                "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)), "max": float(np.max(values))})
    pairs = []
    # The spectrum-only comparator reveals whether fusion adds to the strongest branch.
    for baseline in ("full_stacking", "spectrum_rf"):
        base = rows[rows["model"] == baseline].set_index("seed").loc[seeds]
        for candidate in ("judge_two", "judge_three"):
            other = rows[rows["model"] == candidate].set_index("seed").loc[seeds]
            for metric in METRICS:
                delta = other[metric].to_numpy(float) - base[metric].to_numpy(float)
                tied = np.isclose(delta, 0, rtol=0, atol=1e-12)
                improvement = -delta if metric in LOWER_IS_BETTER else delta
                pairs.append({"candidate": candidate, "baseline": baseline, "metric": metric,
                    "mean_delta": float(np.mean(delta)), "std_delta": float(np.std(delta, ddof=1)),
                    "min_delta": float(np.min(delta)), "max_delta": float(np.max(delta)),
                    "wins": int(((improvement > 0) & ~tied).sum()),
                    "ties": int(tied.sum()), "losses": int(((improvement < 0) & ~tied).sum()),
                    "direction": "lower" if metric in LOWER_IS_BETTER else "higher"})
    return pd.DataFrame(summaries), pd.DataFrame(pairs)


def verify_run(output: Path, config: ExperimentConfig):
    """Check saved boundaries, original-row OOF and serialized real-data predictions."""
    def require(condition, message):
        if not condition:
            raise ValueError(f"Integrity check failed: {message}")

    manifest = pd.read_csv(output / "split_manifest.csv")
    dev = manifest[manifest["partition"] == "development"]
    test = manifest[manifest["partition"] == "test"]
    require(len(dev) + len(test) == len(manifest), "unknown partition")
    require(not manifest["sample_index"].duplicated().any(), "duplicate sample IDs")
    dev_groups, test_groups = set(dev["group_id"]), set(test["group_id"])
    require(not dev_groups & test_groups, "device holdout overlap")
    folds = json.loads((output / "fold_boundaries.json").read_text(encoding="utf-8"))
    seen = []
    group_by_id = manifest.set_index("sample_index")["group_id"]
    require(len(folds["outer"]) == len(folds["inner_within_outer"]), "inner/outer count mismatch")
    for outer, nested in zip(folds["outer"], folds["inner_within_outer"]):
        train_groups, valid_groups = set(outer["train_groups"]), set(outer["valid_groups"])
        require(not train_groups & valid_groups, "outer fold overlap")
        require(train_groups | valid_groups == dev_groups, "outer groups incomplete")
        a, b = outer["train_sample_ids"], outer["valid_sample_ids"]
        require(not set(a) & set(b) and set(a) | set(b) == set(dev["sample_index"]), "outer sample IDs")
        require(set(group_by_id.loc[a]) == train_groups and set(group_by_id.loc[b]) == valid_groups,
                "outer group/sample mapping")
        seen.extend(b)
        require(nested["outer_fold"] == outer["fold"], "inner mapping")
        inner_seen = []
        for inner in nested["inner_folds"]:
            x, y = set(inner["train_groups"]), set(inner["valid_groups"])
            require(not x & y and x | y == train_groups, "inner group leakage")
            inner_seen.extend(y)
        require(len(inner_seen) == len(set(inner_seen)) and set(inner_seen) == train_groups,
                "inner validation coverage")
    require(len(seen) == len(set(seen)) and set(seen) == set(dev["sample_index"]), "OOF sample coverage")
    final_seen = []
    for inner in folds["final_full_inner"]:
        x, y = set(inner["train_groups"]), set(inner["valid_groups"])
        require(not x & y and x | y == dev_groups, "final branch inner leakage")
        final_seen.extend(y)
    require(len(final_seen) == len(set(final_seen)) and set(final_seen) == dev_groups, "final inner coverage")
    oof = pd.read_csv(output / "oof_probabilities.csv")
    require(not oof["sample_index"].duplicated().any() and set(oof["sample_index"]) == set(dev["sample_index"]), "OOF rows")
    expected_fold = dev.set_index("sample_index")["outer_oof_fold"].loc[oof["sample_index"]].to_numpy()
    require(np.array_equal(expected_fold, oof["fold"].to_numpy()), "OOF fold IDs")
    require(np.isfinite(oof[["p_envelope", "p_spectrum", "p_full"]]).all().all(), "OOF nonfinite")
    inputs = pd.read_csv(output / "test_features.csv")
    saved = pd.read_csv(output / "test_predictions.csv")
    require(set(inputs["sample_index"]) == set(test["sample_index"]), "test input rows")
    bundle = joblib.load(output / "experimental_bundle.joblib")
    require(bundle["config"] == asdict(config), "bundle configuration")
    require(set(bundle["training_sample_ids"]) == set(dev["sample_index"]), "bundle training rows")
    require(set(bundle["test_sample_ids"]) == set(test["sample_index"]), "bundle test rows")
    require(set(bundle["model"].training_groups_) == dev_groups, "bundle training devices")
    require(set(bundle["model"].full_.training_groups_) == dev_groups, "full branch training devices")
    predicted = bundle["model"].predict_frame(inputs)
    require(predicted["sample_index"].tolist() == saved["sample_index"].tolist(), "prediction order")
    require(np.array_equal(saved["prediction"], predicted["prediction"]), "reloaded labels")
    np.testing.assert_allclose(saved[list(MODEL_COLUMNS.values())],
        predicted[list(MODEL_COLUMNS.values())], rtol=0, atol=1e-12)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    for name, column in MODEL_COLUMNS.items():
        actual = probability_metrics(inputs["target"].to_numpy(), predicted[column].to_numpy(), config.threshold)
        for metric in METRICS:
            require(np.isclose(actual[metric], metrics[name][metric], rtol=0, atol=1e-12), f"metric {name}/{metric}")
    resampling = json.loads((output / "resampling_log.json").read_text(encoding="utf-8"))
    result = {"seed": config.seed, "status": "verified", "development_rows": len(dev),
        "test_rows": len(test), "development_devices": len(dev_groups), "test_devices": len(test_groups),
        "device_overlap": 0, "outer_folds": len(folds["outer"]), "oof_rows": len(oof),
        "reload_predictions_match": True, "recomputed_metrics_match": True,
        "resampling_operations": len(resampling),
        "adasyn_fallbacks": sum(row["method"] == "random_oversampler_fallback" for row in resampling)}
    write_json(output / "integrity_checks.json", result)
    return result


def write_suite_summary(output, audit, seeds, summary, pairs, coverage):
    def stat(model, metric):
        row = summary[(summary["model"] == model) & (summary["metric"] == metric)].iloc[0]
        if metric in {"fn", "fp"}:
            return f"{row['mean']:.2f} ± {row['std']:.2f}"
        if metric in {"accuracy", "recall", "f1"}:
            return f"{100 * row['mean']:.2f}% ± {100 * row['std']:.2f}%"
        return f"{row['mean']:.4f} ± {row['std']:.4f}"

    labels = {"envelope_rf": "频谱包络 RF", "spectrum_rf": "频谱结构/ROI RF",
              "full_stacking": "完整 17D Stacking", "judge_two": "两路 Judge", "judge_three": "三路 Judge"}
    lines = ["# 多随机种子设备留出验证", "",
        f"固定种子：{', '.join(map(str, seeds))}；共 {len(seeds)} 轮，全部完成后统一汇总。",
        f"数据：{audit['eligible_rows']} 条、{audit['devices']} 个设备组，{audit['sampling_rate']:g} Hz。",
        "", "每轮按相同规则留出 20% 设备，模型共用当轮测试集。树数 300 为默认配置，",
        "实际参数见 validation_protocol.json；阈值固定 0.5，不使用这些结果调参或选阈值。",
        "", "## 均值与样本标准差", "",
        "各轮等权；± 表示不同划分下的样本标准差，不是置信区间。漏报/误报是每轮次数。",
        "", "| 模型 | 准确率 | 润滑不良召回率 | F1 | AUC | Brier（越低越好） | 漏报 | 误报 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in MODEL_COLUMNS:
        lines.append(f"| {labels[model]} | " + " | ".join(stat(model, m)
            for m in ("accuracy", "recall", "f1", "roc_auc", "brier", "fn", "fp")) + " |")
    lines += ["", "## 三路 Judge 对照完整 Stacking：同轮配对比较", "",
              "差值 = 三路 Judge − 完整 Stacking；概率类指标换算为百分点，漏报/误报为次数。",
              "", "| 指标 | 平均差值 | 优 / 平 / 劣轮数 |", "|---|---:|---:|"]
    for metric, label in (("accuracy", "准确率"), ("recall", "召回率"), ("f1", "F1"),
                          ("brier", "Brier"), ("fn", "漏报"), ("fp", "误报")):
        row = pairs[(pairs["candidate"] == "judge_three") & (pairs["baseline"] == "full_stacking")
                    & (pairs["metric"] == metric)].iloc[0]
        delta = f"{row['mean_delta'] * 100:+.3f} 个百分点" if metric in {"accuracy", "recall", "f1"} else f"{row['mean_delta']:+.4f}"
        lines.append(f"| {label} | {delta} | {int(row['wins'])} / {int(row['ties'])} / {int(row['losses'])} |")
    lines += ["", "## 验证完整性与结论边界", "",
        f"- {len(seeds)} 轮均检查设备边界、完整 Stacking 内折边界、OOF 覆盖及保存模型回读一致性。",
        f"- 不同测试集合覆盖 {coverage['unique_test_samples']} 个原始样本、{coverage['unique_test_devices']} 个设备组。",
        f"- {coverage['distinct_device_holdouts']} 个不同设备留出集合；同一数据会在不同轮中重复出现。",
        "- 这是重复设备留出验证，轮与轮并不独立。不能将累计预测条数当成独立新样本，也不据此给出独立样本显著性结论。",
        "- 结果描述同一数据集内对设备划分与模型随机性的敏感度，不等于跨工厂、跨采样率或新采集外部验证。",
        "- 所有种子预先固定；不挑最好的种子，也不根据中间测试结果改变训练配置。",
        "- full_stacking 是按设备分组、折内重采样重训的结构对照，并非旧部署 bundle 的历史性能。",
        "- 两路均属频谱视角；三路 Judge 是固定系数融合分类器，不是 LLM 仲裁训练。",
        "- 不自动部署或替换网页诊断。若准确率、漏报和校准有取舍，应先明确诊断目标，再设计新的验证。",
        "", "详细结果：per_seed_metrics.csv、metric_summary.csv、paired_comparisons.csv。",
        "每个 seed_* 目录保留独立模型、划分、预测和完整性检查。"]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_validation(output: Path, frame, audit, config: ExperimentConfig, seeds):
    from train_multiview_judge import train

    seeds = checked_seeds(seeds)
    protocol = {"seeds": seeds, "fixed_config": asdict(config),
        "feature_sha256": audit["feature_sha256"],
        "models": list(MODEL_COLUMNS), "primary_comparator": "full_stacking",
        "parameters_tuned_on_test": False, "threshold_tuned_on_test": False,
        "aggregation": "Equal weight per seed; sample SD (ddof=1); paired descriptive differences",
        "holdout_policy": "Repeated device holdout; no claim of independent repetitions"}
    # Persist the protocol before fitting any seed, including the already-seen seed 42.
    write_json(output / "validation_protocol.json", protocol)
    manifest = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    rows, integrity, appearances, coefficients = [], [], [], []
    unique_holdouts = set()
    for index, seed in enumerate(seeds, 1):
        if sha256_file(Path(audit["feature_file"])) != audit["feature_sha256"]:
            raise ValueError("Feature file changed during validation")
        print(f"\n===== Seed {seed}: {index}/{len(seeds)} =====", flush=True)
        seed_config = replace(config, seed=seed)
        child = output / f"seed_{seed}"
        child.mkdir(exist_ok=False)
        write_json(child / "run_config.json", {**manifest, "config": asdict(seed_config),
            "shared_audit_directory": str(output.resolve())})
        write_json(child / "data_audit.json", {**audit, "shared_audit_directory": str(output.resolve())})
        try:
            train(child, frame, audit, seed_config)
            verified = verify_run(child, seed_config)
            integrity.append(verified)
            metrics = json.loads((child / "metrics.json").read_text(encoding="utf-8"))
            rows.extend({"seed": seed, "model": model, **values} for model, values in metrics.items())
            test = pd.read_csv(child / "split_manifest.csv")
            test = test[test["partition"] == "test"]
            appearances.append(test[["sample_index", "group_id"]].assign(seed=seed))
            unique_holdouts.add(tuple(sorted(set(test["group_id"]))))
            coef = json.loads((child / "judge_coefficients.json").read_text(encoding="utf-8"))
            coefficients.append({"seed": seed, "intercept": coef["three_intercept"],
                **dict(zip(coef["three_branch_columns"], coef["three_coefficients"]))})
            write_json(child / "status.json", {"status": "completed", "seed": seed, "integrity": "verified"})
        except Exception as error:
            write_json(child / "status.json", {"status": "failed", "seed": seed,
                "error": f"{type(error).__name__}: {error}"})
            raise
        pd.DataFrame(rows).to_csv(output / "per_seed_metrics.csv", index=False, encoding="utf-8-sig")
        write_json(output / "validation_progress.json", {"completed_seeds": seeds[:index],
            "pending_seeds": seeds[index:], "completed_count": index, "planned_count": len(seeds)})
        print(f"Verified seed {seed}; completed {index}/{len(seeds)}", flush=True)
    summary, paired = summarize_metrics(pd.DataFrame(rows), seeds)
    summary.to_csv(output / "metric_summary.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(output / "paired_comparisons.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coefficients).to_csv(output / "judge_coefficients_by_seed.csv", index=False)
    sightings = pd.concat(appearances, ignore_index=True)
    sightings.groupby(["sample_index", "group_id"]).agg(test_appearances=("seed", "nunique")).reset_index().to_csv(
        output / "test_sample_coverage.csv", index=False, encoding="utf-8-sig")
    coverage = {"unique_test_samples": int(sightings["sample_index"].nunique()),
        "unique_test_devices": int(sightings["group_id"].nunique()),
        "distinct_device_holdouts": len(unique_holdouts), "completed_seeds": seeds}
    write_json(output / "validation_integrity.json", {"coverage": coverage, "runs": integrity})
    write_suite_summary(output, audit, seeds, summary, paired, coverage)
    print("\nMulti-seed metric means:", flush=True)
    print(summary.pivot(index="model", columns="metric", values="mean")[[
        "accuracy", "recall", "f1", "roc_auc", "brier", "fn", "fp"]].to_string(), flush=True)
