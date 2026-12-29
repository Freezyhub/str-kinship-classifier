import unittest
import numpy as np
from kinship.calibration import top_label_ece


class CalibrationTests(unittest.TestCase):
    def test_perfect_confident_predictions(self):
        self.assertAlmostEqual(top_label_ece([0, 1], [0, 1], [[1, 0], [0, 1]]), 0)

    def test_overconfidence_measured(self):
        self.assertAlmostEqual(top_label_ece([0, 1], [0, 0], [[.9, .1], [.9, .1]]), .4)

    def test_bad_probabilities_rejected(self):
        with self.assertRaises(ValueError):
            top_label_ece([0], [0], [[1.2, -.2]])


if __name__ == "__main__":
    unittest.main()
