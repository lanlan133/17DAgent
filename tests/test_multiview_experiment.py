"""Leakage boundaries, stale feature detection and serialized offline prediction."""

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multiview_experiment import (
    BRANCH_COLUMNS, ENVELOPE_FEATURES, FEATURES, SPECTRUM_FEATURES,
    ExperimentConfig, MultiViewJudge, audit_dataset, fit_pipeline, group_holdout,
    grouped_folds, probability_metrics,
)


def synthetic_frame():
    rng = np.random.default_rng(19)
    group = np.repeat(np.arange(32), 4)
    target = (group % 2).astype(int)
    features = rng.normal(size=(len(group), 17)) + target[:, None] * 0.5
    frame = pd.DataFrame(features, columns=FEATURES)
    frame["sample_index"] = np.arange(len(group))
    frame["equipment_id"] = [f"device_{g}" for g in group]
    frame["group_id"] = frame["equipment_id"]
    frame["source"] = "source_a"
    frame["sampling_rate"] = 10240.0
    frame["target"] = target
    frame["label"] = np.where(target, "轴承润滑不良", "非轴承润滑不良")
    return frame


class TestDataAudit(unittest.TestCase):
    def test_stale_f6_detected_and_source_collision_grouped_conservatively(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = synthetic_frame()
            frame.loc[1, "source"] = "source_b"  # Same equipment, different source.
            old = frame.iloc[:10].copy()
            old["f6"] += 1
            old.to_csv(root / "train.csv", index=False)
            frame.to_csv(root / "features.csv", index=False)
            eligible, audit = audit_dataset(root / "features.csv", ExperimentConfig(), root,
                                           verify_raw_count=0)
            self.assertEqual(audit["legacy_tables"]["train"]["changed_features"], {"f6": 10})
            self.assertEqual(audit["multisource_groups"], 1)
            self.assertEqual(eligible.loc[0, "group_id"], eligible.loc[1, "group_id"])

    def test_missing_groups_and_cross_device_duplicates_fail_closed(self):
        for problem in ("missing_group", "duplicate_features"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                frame = synthetic_frame()
                if problem == "missing_group":
                    frame.loc[0, "equipment_id"] = None
                else:
                    frame.loc[4, list(FEATURES)] = frame.loc[0, list(FEATURES)].to_numpy()
                frame.to_csv(root / "features.csv", index=False)
                with self.assertRaises(ValueError):
                    audit_dataset(root / "features.csv", ExperimentConfig(), root, verify_raw_count=0)


class TestTrainingBoundaries(unittest.TestCase):
    def test_scaler_and_resampler_only_fit_training_rows(self):
        X = np.arange(30, dtype=float).reshape(15, 2)
        y = np.array([0] * 10 + [1] * 5)
        model = fit_pipeline(X, y, LogisticRegression(), 42)
        np.testing.assert_allclose(model.named_steps["scale"].mean_, X.mean(axis=0))
        self.assertEqual(model.named_steps["resample"].n_input_, len(y))
        model.predict_proba(np.full((3, 2), 1e9))
        np.testing.assert_allclose(model.named_steps["scale"].mean_, X.mean(axis=0))
        self.assertEqual(model.named_steps["resample"].n_input_, len(y))

    def test_nested_oof_and_holdout_groups_never_overlap_and_roundtrip_predicts(self):
        frame = synthetic_frame()
        config = ExperimentConfig(trees=5, folds=3, inner_folds=2, jobs=1)
        train, test = group_holdout(frame.target.to_numpy(), frame.group_id.to_numpy(), config)
        dev = frame.iloc[train].reset_index(drop=True)
        held_out = set(frame.iloc[test].group_id)
        model = MultiViewJudge(config).fit(dev)
        self.assertFalse(held_out & set(model.training_groups_))
        seen = []
        for fold, inner in zip(model.fold_records_, model.outer_inner_records_):
            train_groups, valid_groups = set(fold["train_groups"]), set(fold["valid_groups"])
            self.assertFalse(train_groups & valid_groups)
            self.assertFalse(held_out & (train_groups | valid_groups))
            seen.extend(fold["valid_sample_ids"])
            for inner_fold in inner["inner_folds"]:
                a, b = set(inner_fold["train_groups"]), set(inner_fold["valid_groups"])
                self.assertFalse(a & b)
                self.assertLessEqual(a | b, train_groups)
                self.assertFalse((a | b) & valid_groups)
        self.assertEqual(sorted(seen), sorted(dev.sample_index))
        self.assertEqual(len(seen), len(set(seen)))
        self.assertTrue(np.isfinite(model.oof_probabilities_).all())
        original = model.predict_frame(frame.iloc[test])
        invalid_rate = frame.iloc[test].copy()
        invalid_rate["sampling_rate"] = 5120.0
        with self.assertRaises(ValueError):
            model.predict_frame(invalid_rate)
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "model.joblib"
            joblib.dump(model, bundle)
            loaded = joblib.load(bundle)
            # Inference requires neither target labels nor metadata columns.
            reproduced = loaded.predict_frame(frame.iloc[test][list(FEATURES)])
        for column in (*BRANCH_COLUMNS, "p_judge_two", "p_judge_three"):
            np.testing.assert_allclose(original[column], reproduced[column])
        self.assertLessEqual(set(reproduced.diagnosis), {"轴承润滑不良", "非轴承润滑不良"})
        self.assertFalse(set(ENVELOPE_FEATURES) & set(SPECTRUM_FEATURES))
        self.assertEqual(set(ENVELOPE_FEATURES) | set(SPECTRUM_FEATURES), set(FEATURES))

    def test_insufficient_groups_never_fall_back_to_row_level_cv(self):
        with self.assertRaises(ValueError):
            grouped_folds(np.array([0, 0, 1, 1]), np.array(["a", "a", "b", "b"]), 5, 42)

    def test_probability_metrics_handle_single_class_subgroups(self):
        result = probability_metrics(np.array([0, 0]), np.array([0.1, 0.8]))
        self.assertIsNone(result["roc_auc"])
        self.assertEqual(result["fp"], 1)


if __name__ == "__main__":
    unittest.main()
