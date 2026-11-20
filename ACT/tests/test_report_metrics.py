"""Native-unit offline metrics must exclude padded chunk targets."""
import unittest

import numpy as np

from scripts.report_act_v2 import error_metrics


class ReportMetricsTests(unittest.TestCase):
    def test_padding_and_episode_lengths_do_not_bias_chunk_mae(self):
        valid = np.array([[True, True, True], [True, False, False], [True, True, False]])
        target = np.zeros((3, 3, 6), dtype=np.float32)
        prediction = np.broadcast_to(np.array([1., 3., 9.])[:, None, None], target.shape).copy()
        prediction[~valid] = 1_000_000
        metrics = error_metrics(prediction, target, valid, np.array([10, 10, 20]))
        np.testing.assert_allclose(metrics["chunk_mae"], [4.] * 6)
        np.testing.assert_allclose(metrics["first_action_mae"], [13 / 3] * 6)
        np.testing.assert_allclose(np.array(metrics["horizon_mae"])[:, 0], [13 / 3, 5, 1])
        self.assertEqual(metrics["valid_action_targets"], 6)
        self.assertEqual(metrics["horizon_valid_samples"], [3, 2, 1])
        self.assertEqual(metrics["per_episode"]["10"]["chunk_mae_mean"], 1.5)
        self.assertEqual(metrics["per_episode"]["20"]["chunk_mae_mean"], 9.)


if __name__ == "__main__":
    unittest.main()
