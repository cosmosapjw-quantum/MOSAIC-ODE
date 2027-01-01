import unittest

import numpy as np

from benchmarks.recovery_experiment import compare, reference


class ShortIVP(unittest.TestCase):
    def test_two_refinements(self):
        y, r = reference()
        previous = None
        for count in (4, 8, 16):
            a, b, row = compare(y, count)
            err = np.array([np.max(abs(z-r)) for z in (a, b)])
            self.assertLessEqual(row["max_eta"], 1.e-11)
            self.assertLessEqual(row["max_stage_delta"], 1.e-11)
            if previous is not None:
                self.assertTrue(np.all(err * 2**4.8 < previous))
            previous = err
        self.assertLess(np.max(previous), 1e-11)

    def test_transient_mismatch(self):
        from unittest.mock import patch
        from benchmarks import recovery_experiment as run

        real = run.step
        calls = []

        def corrupt(*args):
            result = real(*args)
            calls.append(True)
            if len(calls) == 4:
                result[0][0] += 1
            return result

        with patch.object(run, "step", corrupt), self.assertRaises(ArithmeticError):
            run.timing(128)
