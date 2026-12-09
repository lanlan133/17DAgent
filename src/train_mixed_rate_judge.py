"""Recompute real-rate MSM features; validate grouped holdouts, then build a local bundle.

Run: python src/train_mixed_rate_judge.py --output-dir reports/mixed_rate_validation
No API calls. Historical features, single-rate models and prior results are retained.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import importlib.metadata
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat

from batch_extract import extract_one_sample, parse_sample_from_row
from multiview_experiment import (
    FEATURES, ExperimentConfig, MultiViewJudge, feature_matrix,
    load_experiment_data, probability_metrics, sha256_file, write_json,
)
from train_multiview_judge import new_output_directory, train
from validate_multiview_judge import MODEL_COLUMNS, checked_seeds, verify_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RATES = (5120., 10240.)


def prepare_features(raw_file, output):
    """Re-read metadata and signal together; no resampling or sample-rate relabeling."""
    raw = loadmat(raw_file)['data']
    rows, excluded = [], []
    for index, raw_row in enumerate(raw):
        sample = parse_sample_from_row(raw_row, index)
        if sample['sampling_rate'] not in RATES:
            excluded.append({'sample_index': index, 'sampling_rate': sample['sampling_rate']})
            continue
        row = extract_one_sample(raw_row, index)
        if not row['feature_valid']:
            raise ValueError(f'Nonfinite features for sample {index+1}')
        rows.append(row)
        if len(rows) % 400 == 0:
            print(f'Recomputed {len(rows)} real-rate samples', flush=True)
    path = output / 'features_5120_10240.csv'
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')
    _, frame = load_experiment_data(path, RATES)
    duplicates = frame.loc[frame.duplicated(list(FEATURES), keep=False)]
    if len(duplicates) and (duplicates.groupby(list(FEATURES)).group_id.nunique() > 1).any():
        raise ValueError('Identical feature vectors cross devices; resolve before training')
    counts = frame.groupby(['sampling_rate', 'target']).size()
    if any(counts.get((rate, label), 0) == 0 for rate in RATES for label in (0, 1)):
        raise ValueError('Both labels are required at each supported sampling rate')
    stats = frame.groupby(['sampling_rate', 'target']).agg(
        samples=('sample_index', 'size'), devices=('group_id', 'nunique')).reset_index()
    stats.to_csv(output / 'data_by_sampling_rate.csv', index=False, encoding='utf-8-sig')
    audit = {'all_rows': len(raw), 'eligible_rows': len(frame), 'devices': frame.group_id.nunique(),
        'sampling_rate': 10240., 'sampling_rates': list(RATES), 'excluded': excluded,
        'class_counts': {str(k): int(v) for k, v in frame.target.value_counts().items()},
        'feature_file': str(path.resolve()), 'feature_sha256': sha256_file(path),
        'raw_sha256': sha256_file(raw_file), 'raw_recomputed_samples': len(frame),
        'warnings': ['5120 Hz has few positive samples; inspect recall and false negatives by rate.'],
        'grouping': 'equipment_id; the same device stays together across rates and sources',
        'resampling_signal': False}
    write_json(output / 'data_audit.json', audit)
    return frame, audit


def per_rate_rows(output, seed, predictions, threshold):
    rows = []
    for rate, subset in predictions.groupby('sampling_rate'):
        if subset.target.nunique() != 2:
            raise ValueError(f'Test subgroup {rate:g} Hz lacks a class')
        for name, column in MODEL_COLUMNS.items():
            rows.append({'seed': seed, 'sampling_rate': float(rate), 'model': name,
                **probability_metrics(subset.target.to_numpy(), subset[column].to_numpy(), threshold),
                'positive': int(subset.target.sum()), 'negative': int((subset.target == 0).sum()),
                'test_devices': int(subset.group_id.nunique()),
                'positive_devices': int(subset.loc[subset.target == 1, 'group_id'].nunique())})
    return rows


def validation_gate(table, integrity, seeds):
    if len(integrity) != len(seeds) or any(r['device_overlap'] for r in integrity):
        return False
    judge = table[table.model == 'judge_three']
    return all(len(judge[judge.sampling_rate == rate]) == len(seeds)
               and judge.loc[judge.sampling_rate == rate, 'recall'].mean() > 0
               for rate in RATES)


def write_summary(output, table, gate):
    lines = ['混合采样率设备互斥验证（5120 / 10240 Hz）', '',
        '阈值固定0.5；种子0、1、42预先固定；各轮测试设备不参与该轮训练、标准化或ADASYN。',
        '各轮不是独立新数据；下面的均值和标准差仅反映设备划分与模型随机性的变化。',
        '5120 Hz仅15条阳性样本，分采样率结果需结合每轮阳性样本数和设备数解释。', '',
        '采样率 | 模型 | 准确率均值±SD | 召回率均值±SD | 平均漏报 | 每轮测试阳性数']
    for (rate, model), part in table.groupby(['sampling_rate', 'model']):
        lines.append(f'{rate:g} | {model} | {part.accuracy.mean():.4f}±{part.accuracy.std():.4f}'
            f' | {part.recall.mean():.4f}±{part.recall.std():.4f} | {part.fn.mean():.2f}'
            f' | {part.positive.astype(int).tolist()}')
    lines += ['', f'本地启用检查：{"通过" if gate else "未通过"}。',
        '检查包括：设备及内外折边界、完整OOF覆盖、模型回读预测一致、每种采样率每轮测试含两类，',
        '并且两种采样率的平均阳性召回率均非零。这是原型启用条件，不是跨现场可靠性认证。',
        '完整Stacking基线与三路Judge使用同一轮的训练/测试设备；旧部署权重未用于测试评分。',
        '如生成生产模型，该模型在验证结束后用全部1651条数据重训；上述指标来自留出模型，',
        '不能把生产模型对训练样本的诊断结果当成独立测试准确率。']
    (output / 'VALIDATION_SUMMARY.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8-sig')


def run(raw_file, output, model_output, trees=300, jobs=2):
    seeds = checked_seeds([0, 1, 42])
    config = ExperimentConfig(sampling_rates=RATES, trees=trees, jobs=jobs)
    protocol = {'seeds': seeds, 'config': asdict(config), 'threshold_tuning': False,
        'grouping': 'equipment_id across all rates', 'holdout_candidates': 200,
        'selection': 'sample/class/rate-label balance only; no model scores',
        'activation_gate': 'all integrity checks; both classes per rate/seed; mean recall > 0 for each rate',
        'python': platform.python_version(),
        'versions': {p: importlib.metadata.version(p) for p in ('numpy','pandas','scikit-learn','imbalanced-learn','xgboost','joblib')},
        'code_sha256': {p: sha256_file(PROJECT_ROOT/'src'/p) for p in
            ('train_mixed_rate_judge.py','multiview_experiment.py','train_multiview_judge.py',
             'validate_multiview_judge.py','msm_features.py','batch_extract.py','data_loader.py','config.py')}}
    if model_output.exists():
        raise FileExistsError(f'Refusing to overwrite {model_output}')
    write_json(output / 'validation_protocol.json', protocol)
    frame, audit = prepare_features(raw_file, output)
    rows, overall, integrity = [], [], []
    for seed in seeds:
        if sha256_file(Path(audit['feature_file'])) != audit['feature_sha256']:
            raise ValueError('Feature file changed during validation')
        child = output / f'seed_{seed}'
        child.mkdir()
        setting = replace(config, seed=seed)
        write_json(child/'run_config.json', {'config': asdict(setting), 'protocol': protocol})
        print(f'===== Mixed-rate grouped validation: seed {seed} =====', flush=True)
        train(child, frame, audit, setting)
        integrity.append(verify_run(child, setting))
        predicted = pd.read_csv(child/'test_predictions.csv')
        rows += per_rate_rows(child, seed, predicted, setting.threshold)
        metrics = __import__('json').loads((child/'metrics.json').read_text(encoding='utf-8'))
        overall += [{'seed': seed, 'model': name, **m} for name, m in metrics.items()]
        pd.DataFrame(rows).to_csv(output/'metrics_by_rate_and_seed.csv', index=False, encoding='utf-8-sig')
        write_json(output/'progress.json', {'completed_seeds': [r['seed'] for r in integrity]})
    table = pd.DataFrame(rows)
    pd.DataFrame(overall).to_csv(output/'overall_metrics_by_seed.csv', index=False, encoding='utf-8-sig')
    summary = table.groupby(['sampling_rate','model'])[['accuracy','recall','f1','roc_auc','brier','fn','fp']].agg(['mean','std'])
    summary.to_csv(output/'metrics_by_rate_summary.csv', encoding='utf-8-sig')
    gate = validation_gate(table, integrity, seeds)
    validation = {'status': 'passed' if gate else 'failed', 'seeds': seeds,
        'integrity': integrity, 'per_sampling_rate': {f'{rate:g}': {
            'accuracy_mean': float(p.accuracy.mean()), 'accuracy_std': float(p.accuracy.std()),
            'recall_mean': float(p.recall.mean()), 'recall_std': float(p.recall.std()),
            'test_positive_counts': p.positive.astype(int).tolist(),
            'false_negatives': p.fn.astype(int).tolist()}
            for rate, p in table[table.model == 'judge_three'].groupby('sampling_rate')},
        'report_directory': str(output.resolve())}
    write_json(output/'validation_results.json', validation)
    write_summary(output, table, gate)
    print(summary.to_string(), flush=True)
    if not gate:
        raise RuntimeError('Mixed-rate activation gate failed; prior deployment remains unchanged')
    print('===== Refit production model on all eligible devices =====', flush=True)
    model = MultiViewJudge(config).fit(frame)
    # Include each rate/class stratum, including the small 5120-positive subgroup.
    parts = [g.sample(n=min(16, len(g)), random_state=42) for _, g in frame.groupby(['sampling_rate','target'])]
    background = feature_matrix(pd.concat(parts))
    bundle = {'format_version': 2, 'model_name': '三路 Judge（5120 / 10240 Hz）',
        'model': model, 'config': asdict(config), 'supported_sampling_rates': list(RATES),
        'validation': validation, 'feature_columns': list(FEATURES),
        'feature_sha256': audit['feature_sha256'], 'raw_sha256': audit['raw_sha256'],
        'training_sample_ids': frame.sample_index.astype(int).tolist(),
        'training_group_count': int(frame.group_id.nunique()),
        'shap_background_raw': background,
        'shap_config': {'algorithm': 'kernel_shap', 'background_source': 'real_training_rate_class_strata',
            'background_size': len(background), 'nsamples': 256,
            'explained_output': 'p_full (完整 17D Stacking 分支概率)'}}
    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_output)
    loaded = joblib.load(model_output)
    probe = frame.groupby('sampling_rate').head(2)
    np.testing.assert_allclose(model.predict_frame(probe).p_judge_three,
                               loaded['model'].predict_frame(probe).p_judge_three, rtol=0, atol=1e-12)
    write_json(output/'status.json', {'status': 'completed', 'model': str(model_output.resolve()),
        'sha256': sha256_file(model_output), 'production_rows': len(frame), 'validation': validation})
    print('COMPLETED', model_output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-file', type=Path, default=PROJECT_ROOT/'data/raw/1753data_2.mat')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT/'reports/mixed_rate_5120_10240')
    parser.add_argument('--model-output', type=Path, default=PROJECT_ROOT/'models/MultiView_Judge_MixedRate_Bundle.joblib')
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    if args.trees < 1 or args.jobs < 1:
        parser.error('trees and jobs must be positive')
    output = new_output_directory(args.output_dir, 'mixed_rate')
    try:
        run(args.raw_file, output, args.model_output, args.trees, args.jobs)
    except Exception as error:
        write_json(output/'status.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}'})
        raise


if __name__ == '__main__':
    main()
