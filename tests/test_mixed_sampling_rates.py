"""Verify rate metadata, real-rate extraction, and cross-rate device boundaries."""
import sys, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from multiview_experiment import (
    ExperimentConfig, MultiViewJudge, FEATURES, check_sampling_rates,
    group_holdout, load_experiment_data, supported_sampling_rates,
)
from test_multiview_experiment import synthetic_frame
from msm_features import analyze_signal


class TestMixedRates(unittest.TestCase):
    def test_legacy_config_remains_single_rate_and_new_predict_requires_metadata(self):
        legacy = ExperimentConfig()
        self.assertEqual(supported_sampling_rates(legacy), (10240.,))
        mixed = ExperimentConfig(sampling_rates=(5120.,10240.))
        frame = synthetic_frame()
        frame.loc[::2, 'sampling_rate'] = 5120.
        check_sampling_rates(frame, mixed)
        with self.assertRaises(ValueError):
            check_sampling_rates(frame, legacy)
        with self.assertRaises(ValueError):
            check_sampling_rates(frame.drop(columns='sampling_rate'), mixed)
        for bad in (np.nan, 7680., np.inf, -1):
            invalid = frame.copy()
            invalid.loc[0,'sampling_rate'] = bad
            with self.assertRaises(ValueError):
                check_sampling_rates(invalid, mixed)

    def test_holdout_keeps_same_device_together_across_rates_and_contains_both_labels(self):
        frame = synthetic_frame()
        frame.loc[::2, 'sampling_rate'] = 5120.
        config = ExperimentConfig(sampling_rates=(5120.,10240.), trees=3, folds=2, inner_folds=2, jobs=1)
        train, test = group_holdout(frame.target.to_numpy(), frame.group_id.to_numpy(), config,
                                  sampling_rates=frame.sampling_rate.to_numpy())
        self.assertFalse(set(frame.iloc[train].group_id) & set(frame.iloc[test].group_id))
        for subset in (frame.iloc[train], frame.iloc[test]):
            for _, rate_frame in subset.groupby('sampling_rate'):
                self.assertEqual(set(rate_frame.target), {0,1})
        model = MultiViewJudge(config).fit(frame.iloc[train].reset_index(drop=True))
        predicted = model.predict_frame(frame.iloc[test])
        np.testing.assert_array_equal(predicted.sampling_rate, frame.iloc[test].sampling_rate)
        self.assertTrue(np.isfinite(predicted.p_judge_three).all())
        for fold in model.fold_records_:
            self.assertFalse(set(fold['train_groups']) & set(fold['valid_groups']))

    def test_loader_accepts_only_declared_rates(self):
        frame = synthetic_frame()
        frame.loc[::2,'sampling_rate'] = 5120.
        frame.loc[0,'sampling_rate'] = 7680.
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'features.csv'
            frame.to_csv(path,index=False)
            _, actual = load_experiment_data(path,(5120.,10240.))
            self.assertEqual(len(actual),len(frame)-1)
            self.assertEqual(set(actual.sampling_rate),{5120.,10240.})

    def test_domain_uses_report_bundle_rates_and_keeps_legacy_behavior(self):
        from diagnosis_agent import check_model_domain
        self.assertFalse(check_model_domain(5120.)["validated"])
        self.assertTrue(check_model_domain(5120., [5120.,10240.])["validated"])
        self.assertTrue(check_model_domain(10240., [5120.,10240.])["validated"])
        self.assertFalse(check_model_domain(7680., [5120.,10240.])["validated"])

    def test_activation_gate_rejects_zero_sensitivity_or_device_overlap(self):
        from train_mixed_rate_judge import validation_gate
        table = pd.DataFrame([{"seed": seed,"sampling_rate": rate,"model": "judge_three", "recall": .5}
                              for seed in (0,1,42) for rate in (5120.,10240.)])
        integrity = [{"device_overlap": 0} for _ in (0,1,42)]
        self.assertTrue(validation_gate(table,integrity,[0,1,42]))
        broken = table.copy()
        broken.loc[broken.sampling_rate == 5120.,"recall"] = 0.
        self.assertFalse(validation_gate(broken,integrity,[0,1,42]))
        self.assertFalse(validation_gate(table,[{"device_overlap": 1}]*3,[0,1,42]))

    def test_frequency_axis_and_cutoff_follow_real_rate(self):
        count=4096
        signal=np.random.default_rng(3).normal(size=count)
        low=analyze_signal(signal,5120.)
        high=analyze_signal(signal,10240.)
        # Same waveform samples interpreted with different real rates must have different Hz axes.
        np.testing.assert_allclose(high['frequency'],2*low['frequency'])
        self.assertEqual(low['frequency'][-1],2560.)
        self.assertEqual(high['frequency'][-1],5120.)


if __name__ == '__main__':
    unittest.main()
