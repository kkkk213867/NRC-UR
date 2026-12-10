"""Focused checks for grouping, strict timing and acceptance semantics."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
from router import apply_gate, calibrate_gate, candidate_rows, stack_actions
from strict_router import DEFAULT_COSTS, build_episodes, stable_target_fold, summarize
from electricity_benchmark import evaluate_client


ROOT = Path(__file__).resolve().parents[1]


class RouterTests(unittest.TestCase):
    def scores(self):
        return pd.DataFrame({"episode_index":[0,1,2],"target_id":["A","B","C"],
                             "action":["latest_release"]*3,"probe_mean":[0.1,0.2,0.3],
                             "gain":[-0.4,0.3,0.4]})

    def test_gate_screens_harm(self):
        gate=calibrate_gate(self.scores(),"probe_mean",["latest_release"],0.0,0.0,0.0)
        actions=apply_gate(self.scores(),"probe_mean",["latest_release"],gate["threshold"])
        self.assertEqual(actions[0],"cumulative_active")
        self.assertEqual(actions[1],"latest_release")
        self.assertEqual(gate["calibration_negative_target_rate"],0.0)

    def test_no_positive_gain_returns_fallback(self):
        scores=self.scores(); scores["gain"]=-1.0
        gate=calibrate_gate(scores,"probe_mean",["latest_release"],0.0,0.0,0.0)
        self.assertTrue(np.isposinf(gate["threshold"]))
        self.assertEqual(set(apply_gate(scores,"probe_mean",["latest_release"],gate["threshold"]).values()),{"cumulative_active"})

    def test_threshold_is_strict(self):
        actions=apply_gate(self.scores(),"probe_mean",["latest_release"],0.2)
        self.assertEqual(actions[1],"cumulative_active")
        self.assertEqual(actions[2],"latest_release")

    def test_action_tie_break(self):
        scores=pd.DataFrame({"episode_index":[0,0],"target_id":["A","A"],
                             "action":["sliding_window","latest_release"],"probe_mean":[0.2,0.2]})
        self.assertEqual(candidate_rows(scores,"probe_mean",list(scores.action)).iloc[0].action,"latest_release")

    def test_fold_is_repeatable(self):
        self.assertEqual(stable_target_fold("A",41,5),stable_target_fold("A",41,5))
        self.assertIn(stable_target_fold("A",41,5),range(5))

    def test_future_labels_absent_from_current_features(self):
        episodes=pd.read_csv(ROOT / "data/electricity/confirmation_episodes.csv.gz").head(3)
        features=stack_actions(episodes,include_labels=False)
        altered=episodes.copy()
        for col in altered:
            if col.endswith("_value"):
                altered[col]=altered[col]*100+777
        pd.testing.assert_frame_equal(features,stack_actions(altered,include_labels=False))
        self.assertNotIn("gain",features.columns)
        self.assertNotIn("positive_gain",features.columns)

    def test_episodes_rebuild(self):
        batches=pd.read_csv(ROOT / "data/electricity/confirmation_batches.csv.gz")
        episodes=build_episodes(batches,3,1,0.1,DEFAULT_COSTS,"cumulative_active")
        self.assertEqual(len(episodes),601)
        self.assertTrue((episodes.evaluation_end_position>episodes.decision_position).all())

    def test_recorded_metrics(self):
        pred=pd.read_csv(ROOT / "results/reference/electricity/predictions.csv.gz")
        _,summary,_=summarize(pred)
        row=summary.set_index("method").loc["psr_probability_all_r0.05_a0.00"]
        self.assertAlmostEqual(row.regret_reduction_mean*100,24.65,places=2)
        self.assertEqual(row.max_negative_folds,0)
        self.assertEqual(row.max_negative_targets,14)

    def test_electricity_action_refit_from_daily_data(self):
        batches=pd.read_csv(ROOT / "data/electricity/development_batches.csv.gz")
        endpoint=sorted(batches.endpoint.unique())[0]
        client=endpoint.split("|")[0]
        daily=pd.read_parquet(ROOT / "data/electricity/electricity_daily.parquet")
        actual=pd.DataFrame(evaluate_client(client,daily[client],4,4,10.0,True))
        expected=batches[batches.endpoint.eq(endpoint)]
        keys=["strategy","release_position"]
        columns=keys+["n_train","n_test","mse","normalizer_mse","mse_norm"]
        pd.testing.assert_frame_equal(actual[columns].sort_values(keys).reset_index(drop=True),
                                      expected[columns].sort_values(keys).reset_index(drop=True),
                                      check_dtype=False,rtol=1e-8,atol=1e-10)


if __name__ == "__main__":
    unittest.main()
