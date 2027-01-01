"""FP64 reference checks for the R5 split, including the R6 counterexample."""
import unittest

import numpy as np
from scipy.linalg import solve_banded

from benchmarks.recovery_schur import Schur, backward_error


def manufactured(t):
    d = np.array([[1., -1.], [3., 4.]])
    a = np.array([[-.5-2*t, -1.], [4.5+2*t, 4.]])
    w = -np.eye(8, k=2) - np.eye(8, k=-2)
    for i, mat in zip(range(0, 8, 2), [d, a, a, d]):
        w[i:i+2, i:i+2] = mat
    ab = np.zeros((5, 8))
    i, j = w.nonzero()
    ab[2+i-j, j] = w[i, j]
    return w, ab


class SchurTests(unittest.TestCase):
    def test_noncommuting_partitions_and_causal_solves(self):
        rng = np.random.default_rng(601)
        for n in [1, 2, 3, 6, 31, 32, 33, 127, 128, 129, 511, 512, 513]:
            # Offsets +/-1 across a cut may be nonzero, and +/-2 nonsymmetric.
            ab = rng.uniform(-1., 1., (5, 2*n))
            ab[2] += 7.
            for cuts in ([], [n//2], sorted(set([0, 1 % n, n-1])), list(range(2, n, 7))):
                with self.subTest(n=n, cuts=cuts):
                    work = ab.copy()
                    op = Schur(work, cuts)
                    work.fill(0)  # A mutable Jacobian cannot change a frozen attempt.
                    x = np.zeros(2*n)
                    for stage in range(8):
                        b = np.sin(x) + rng.normal(size=x.shape)
                        original = b.copy()
                        x = op.solve(b)
                        np.testing.assert_array_equal(b, original)
                        np.testing.assert_allclose(x, solve_banded((2, 2), ab, b),
                                                   atol=2e-14, rtol=2e-14)
                        self.assertLessEqual(backward_error(ab, b, x), 1e-11)
                    self.assertFalse(op.fallback)
                    self.assertLessEqual(op.max_eta, 1e-11)

    def test_singular_and_near_singular_interior(self):
        for t in (0., 2.**-40, -2.**-40):
            w, ab = manufactured(t)
            if t == 0:
                np.testing.assert_allclose(np.linalg.det(w), -74.)
                np.testing.assert_array_equal(w[2:6, 2:6] @ [2., -3., 2., -3.], 0.)
            op = Schur(ab, [0, 3])
            for b in (np.arange(8.), np.arange(8.)[::-1]):
                np.testing.assert_allclose(op.solve(b), np.linalg.solve(w, b), atol=2e-13)
            self.assertTrue(op.fallback)
            self.assertLessEqual(op.max_eta, 1e-11)

    def test_original_equation_catches_corruption(self):
        w, ab = manufactured(0.01)
        op = Schur(ab, [0, 3])
        x = op.solve(np.arange(8.))
        self.assertFalse(op.fallback)
        np.testing.assert_allclose(w @ x, np.arange(8.), atol=1e-12)
        x[4] += 0.01
        self.assertGreater(backward_error(ab, np.arange(8.), x), 1e-11)

    def test_zero_and_extreme_residuals(self):
        w, ab = manufactured(0.)
        z = np.zeros(8)
        self.assertEqual(backward_error(ab, z, z), 0.)
        self.assertEqual(backward_error(ab, np.ones(8), z), 1.)
        ab.fill(0.)
        for mag in (1e308, 1e-307):
            ab[2] = mag
            x = np.ones(8)
            b = np.full(8, mag)
            self.assertEqual(backward_error(ab, b, x), 0.)
            x[0] = -1.
            self.assertAlmostEqual(backward_error(ab, b, x), 1.)

    def test_invalid_inputs_and_singular_global(self):
        _, ab = manufactured(0.)
        for cuts in [[1, 1], [1.0], [4], [-1], [True], [2, 1]]:
            with self.assertRaises(ValueError):
                Schur(ab, cuts)
        for bad in (ab[:, :-1], ab[:-1], ab*np.nan, ab.astype(complex)):
            with self.assertRaises(ValueError):
                Schur(bad, [])
        op = Schur(ab, [0])
        for b in (np.empty(7), np.full(8, np.inf), np.ones(8, dtype=complex)):
            with self.assertRaises(ValueError):
                op.solve(b)
        with self.assertRaises(np.linalg.LinAlgError):
            Schur(np.zeros_like(ab), [0, 2]).solve(np.zeros(8))

    def test_all_small_partitions_against_dense_residual(self):
        from itertools import combinations
        rng = np.random.default_rng(20270101)
        for n in range(1, 9):
            for count in range(n+1):
                for cuts in combinations(range(n), count):
                    ab = rng.uniform(-3, 3, (5, 2*n))
                    b = rng.uniform(-5, 5, 2*n)
                    w = np.zeros((2*n, 2*n))
                    for j in range(2*n):
                        for i in range(max(0, j-2), min(2*n, j+3)):
                            w[i, j] = ab[2+i-j, j]
                    op = Schur(ab, cuts)
                    x = op.solve(b)
                    x0 = solve_banded((2, 2), ab, b)
                    def norm(a):
                        return np.linalg.norm(a, np.inf)
                    eta = norm(w @ x-b) / (norm(w)*norm(x) + norm(b))
                    self.assertLessEqual(eta, 1e-11)
                    self.assertLess(abs(eta-op.max_eta), 8*np.finfo(float).eps)
                    self.assertLess(norm(x-x0) / max(1., norm(x0)), 1e-10)

    def test_brusselator_frozen_attempt(self):
        from benchmarks.step_oracle import brusselator_1d_jac_ab
        for n in (64, 128, 512, 513, 1024, 4096):
            u = 1. + 0.1*np.sin(np.pi*np.arange(1, n+1)/(n+1))
            y = np.column_stack((u, np.full(n, 3.))).ravel()
            for shift in (50., 1e3, 1e8):
                _, _, ab = brusselator_1d_jac_ab(y, shift)
                op = Schur(ab, range(31, n, 32))
                b = y.copy()
                for _ in range(8):  # Causal manufactured RHS, not a time step.
                    x = op.solve(b)
                    x0 = solve_banded((2, 2), ab, b)
                    np.testing.assert_allclose(x, x0, atol=1e-13, rtol=1e-13)
                    b = y + np.sin(x)
                self.assertFalse(op.fallback)
                self.assertLessEqual(op.max_eta, 1e-11)

    def test_corrupt_back_substitution_retries_whole(self):
        w, ab = manufactured(0.01)
        op = Schur(ab, [0, 3])
        self.assertFalse(op.fallback)
        op._parts[0][-1][0, 0] += 1.  # deliberately perturb an interior response
        for b in (np.arange(8.), np.ones(8)):
            x = op.solve(b)
            self.assertTrue(op.fallback)
            np.testing.assert_allclose(w @ x, b, atol=1e-12)
