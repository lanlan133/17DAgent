"""Audit/train/predict an isolated spectral multiview Judge experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import importlib.metadata
from pathlib import Path
import platform
import uuid

import joblib
import numpy as np
import pandas as pd

from multiview_experiment import (
    BRANCH_COLUMNS, PROJECT_ROOT, ExperimentConfig, MultiViewJudge, audit_dataset,
    calibration_rows, group_holdout, probability_metrics, sha256_file, write_json,
)


def new_output_directory(path: Path | None, mode: str) -> Path:
    output = path or (PROJECT_ROOT / "reports" / "multiview_judge" /
        f"{datetime.now():%Y%m%d_%H%M%S}_{mode}_{uuid.uuid4().hex[:6]}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite a nonempty run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return output


def write_summary(output, audit, metrics=None):
    lines = ["# 独立多视角 Judge 实验", "",
        f"- 当前特征表：{audit['all_rows']} 条；采样率 {audit.get('sampling_rates', [audit['sampling_rate']])} Hz：{audit['eligible_rows']} 条。",
        f"- 设备组：{audit['devices']}；按 equipment_id 保守分组，同名跨来源设备不跨集合。",
        f"- 标签 0（非轴承润滑不良）：{audit['class_counts']['0']}；标签 1（轴承润滑不良）：{audit['class_counts']['1']}。",
        "- 频谱包络分支：f10～f14；频谱结构/ROI 分支：f1～f9、f15～f17。均非时域分支。",
        f"- 原始信号抽查重算：{audit['raw_recomputed_samples']} 条通过。", "",
        "## 数据审计发现", ""]
    lines.extend(f"- {message}" for message in audit["warnings"])
    if metrics:
        lines += ["", "## 同一设备留出集的对照结果", "",
            "| 模型 | Accuracy | Recall | F1 | AUC | Brier | FN | FP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, m in metrics.items():
            lines.append(f"| {name} | {m['accuracy']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['brier']:.4f} | {m['fn']} | {m['fp']} |")
        lines += ["", "## 结果适用范围", "",
            "- 所有模型使用相同的设备留出集与固定 0.5 阈值；未使用测试指标选参数或选模型。",
            "- full_stacking 是按原 RF/XGBoost/SVM + 17D 透传结构、使用严格分组折内重采样重新训练的基线，并非加载部署 bundle。",
            "- 当前仅一次设备留出实验；不据此自动替换线上模型或声称跨工况普遍提升。",
            "- 三路存在信息重叠；Judge 为固定系数逻辑回归，不代表 LLM 推理或动态注意力。",
            "- 原 Stacking SHAP 只能解释 full 分支；本实验未实现新完整链路 SHAP。",
            "- 设备标识及标签来自数据表；同一设备双标签需要原始记录确认，不能据此认定错标。",
            "- 如出现 ADASYN 不适用的小/可分离训练折，已记录 RandomOverSampler 回退，详见 resampling_log.json。"]
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train(output, frame, audit, config):
    groups = frame["group_id"].to_numpy(str)
    y = frame["target"].to_numpy(int)
    rates = frame["sampling_rate"].to_numpy(float) if getattr(config, "sampling_rates", None) else None
    development, test = group_holdout(y, groups, config, sampling_rates=rates)
    dev_frame = frame.iloc[development].reset_index(drop=True)
    test_frame = frame.iloc[test].reset_index(drop=True)
    test_frame.to_csv(output / "test_features.csv", index=False, encoding="utf-8-sig")
    split = frame.loc[:, [c for c in ("sample_index", "equipment_id", "group_id", "source", "target", "sampling_rate") if c in frame]].copy()
    split["partition"] = "development"
    split.loc[test, "partition"] = "test"
    split["outer_oof_fold"] = -1
    split.to_csv(output / "split_manifest.csv", index=False, encoding="utf-8-sig")
    split_summary = {"development_rows": len(development), "test_rows": len(test),
        "development_groups": sorted(set(groups[development])), "test_groups": sorted(set(groups[test])),
        "device_overlap": len(set(groups[development]) & set(groups[test])),
        "development_class_counts": {str(c): int((y[development] == c).sum()) for c in (0, 1)},
        "test_class_counts": {str(c): int((y[test] == c).sum()) for c in (0, 1)},
        "selection": "200 seeded GroupShuffleSplit candidates; closest sample/class balance, no model scores"}
    write_json(output / "split_summary.json", split_summary)
    model = MultiViewJudge(config).fit(dev_frame)
    split.loc[development, "outer_oof_fold"] = model.oof_fold_
    split.to_csv(output / "split_manifest.csv", index=False, encoding="utf-8-sig")
    oof = dev_frame[["sample_index", "equipment_id", "group_id", "target"]].copy()
    oof["fold"] = model.oof_fold_
    for i, name in enumerate(BRANCH_COLUMNS):
        oof[name] = model.oof_probabilities_[:, i]
    oof.to_csv(output / "oof_probabilities.csv", index=False, encoding="utf-8-sig")
    oof[list(BRANCH_COLUMNS)].corr().to_csv(output / "oof_probability_correlations.csv")
    write_json(output / "fold_boundaries.json", {"outer": model.fold_records_,
        "inner_within_outer": model.outer_inner_records_, "final_full_inner": model.full_.fold_records_})
    write_json(output / "resampling_log.json", model.resampling_records_)
    predictions = model.predict_frame(test_frame)
    predictions.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")
    metrics = {}
    calibration = []
    for name, column in (("envelope_rf", "p_envelope"), ("spectrum_rf", "p_spectrum"),
                         ("full_stacking", "p_full"), ("judge_two", "p_judge_two"),
                         ("judge_three", "p_judge_three")):
        metrics[name] = probability_metrics(y[test], predictions[column].to_numpy(), config.threshold)
        calibration.extend({"model": name, **row} for row in calibration_rows(y[test], predictions[column]))
    by_rate = {}
    if "sampling_rate" in predictions:
        for rate, subset in predictions.groupby("sampling_rate"):
            by_rate[f"{rate:g}"] = {name: probability_metrics(subset.target.to_numpy(), subset[column].to_numpy(), config.threshold)
                for name, column in (("envelope_rf", "p_envelope"), ("spectrum_rf", "p_spectrum"),
                                     ("full_stacking", "p_full"), ("judge_two", "p_judge_two"), ("judge_three", "p_judge_three"))}
        write_json(output / "metrics_by_sampling_rate.json", by_rate)
    write_json(output / "metrics.json", metrics)
    pd.DataFrame(metrics).T.to_csv(output / "metrics.csv", encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(output / "calibration_bins.csv", index=False)
    write_json(output / "judge_coefficients.json", {
        "three_branch_columns": list(BRANCH_COLUMNS),
        "three_coefficients": model.judge_three_.coef_[0].tolist(),
        "three_intercept": float(model.judge_three_.intercept_[0]),
        "two_coefficients": model.judge_two_.coef_[0].tolist(),
        "two_intercept": float(model.judge_two_.intercept_[0]),
        "interpretation": "Fixed learned log-odds coefficients, not per-sample attention or causal effects"})
    if "source" in predictions:
        per_source = [{"source": str(source), **probability_metrics(
            subset.target.to_numpy(), subset.p_judge_three.to_numpy(), config.threshold)}
            for source, subset in predictions.groupby("source", dropna=False)]
        pd.DataFrame(per_source).to_csv(output / "test_metrics_by_source.csv", index=False, encoding="utf-8-sig")
    bundle = {"format_version": 1, "experimental_only": True, "model": model,
              "config": asdict(config), "feature_sha256": audit["feature_sha256"],
              "training_sample_ids": dev_frame["sample_index"].tolist(),
              "test_sample_ids": test_frame["sample_index"].tolist()}
    joblib.dump(bundle, output / "experimental_bundle.joblib")
    write_summary(output, audit, metrics)
    print(pd.DataFrame(metrics).T[["accuracy", "recall", "f1", "roc_auc", "brier", "fn", "fp"]].to_string(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "train", "validate"):
        child = sub.add_parser(command)
        child.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/features/features.csv")
        child.add_argument("--raw-file", type=Path, default=PROJECT_ROOT / "data/raw/1753data_2.mat")
        child.add_argument("--verify-raw-count", type=int, default=8)
        child.add_argument("--sampling-rate", type=float, default=10240.0)
        child.add_argument("--output-dir", type=Path)
        child.add_argument("--seed", type=int, default=42)
        if command in {"train", "validate"}:
            child.add_argument("--test-size", type=float, default=0.2)
            child.add_argument("--folds", type=int, default=5)
            child.add_argument("--inner-folds", type=int, default=3)
            child.add_argument("--trees", type=int, default=300)
            child.add_argument("--jobs", type=int, default=2)
        if command == "validate":
            from validate_multiview_judge import DEFAULT_SEEDS
            child.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    predict = sub.add_parser("predict")
    predict.add_argument("--bundle", type=Path, required=True, help="Only load a trusted locally generated bundle")
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "predict":
        if args.output.exists():
            raise ValueError("Prediction output already exists")
        bundle = joblib.load(args.bundle)
        frame = pd.read_csv(args.data)
        predictions = bundle["model"].predict_frame(frame)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"Predicted {len(predictions)} rows: {args.output}")
        return
    config = ExperimentConfig(**{key: getattr(args, key) for key in asdict(ExperimentConfig())
                                 if hasattr(args, key)})
    if config.trees < 1 or config.jobs == 0 or config.folds < 2 or config.inner_folds < 2:
        raise ValueError("Invalid trees/jobs/fold settings")
    if args.verify_raw_count < 0:
        raise ValueError("verify-raw-count cannot be negative")
    if args.command == "validate":
        from validate_multiview_judge import checked_seeds
        checked_seeds(args.seeds)
    output = new_output_directory(args.output_dir, args.command)
    print(f"Isolated output directory: {output}", flush=True)
    versions = {name: importlib.metadata.version(name) for name in (
        "numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "joblib")}
    code_files = [Path(__file__), PROJECT_ROOT / "src/multiview_experiment.py",
                  PROJECT_ROOT / "src/msm_features.py", PROJECT_ROOT / "src/config.py",
                  PROJECT_ROOT / "src/validate_multiview_judge.py"]
    write_json(output / "run_config.json", {"config": asdict(config), "python": platform.python_version(),
        "dependencies": versions, "code_sha256": {p.name: sha256_file(p) for p in code_files},
        "feature_file": str(args.data.resolve()), "raw_file": str(args.raw_file.resolve()),
        "verify_raw_count": args.verify_raw_count})
    try:
        frame, audit = audit_dataset(args.data, config, output, args.raw_file, args.verify_raw_count)
        write_summary(output, audit)
        if args.command == "train":
            train(output, frame, audit, config)
        elif args.command == "validate":
            from validate_multiview_judge import run_validation
            run_validation(output, frame, audit, config, args.seeds)
        write_json(output / "status.json", {"status": "completed", "command": args.command})
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    print(f"Completed: {output}", flush=True)


if __name__ == "__main__":
    main()
