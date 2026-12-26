# SPDX-License-Identifier: MIT
"""CPU regression tests for the H16 accumulator and the V4k metric."""
import ast
import hashlib
import importlib.util
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parent / "urtq_oracle.py"
spec = importlib.util.spec_from_file_location("urtq_oracle", SOURCE)
oracle = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"torch": None, "pqx_ext": None}):
    spec.loader.exec_module(oracle)


# Recorded FP16 operands, GPU FP32 bits and raw error constants.
WITNESSES = {
    "sm_86": (
        [-6.99609375, -8192.0, 5.1015625, 4.5390625, 4.84375, -4.484375, 6.25, -4.484375,
         5.0, -4.0234375, -6.67578125, -6.66015625, 6.3828125, -6.8046875, -7.69921875, 6.28125],
        [-0.020751953125, -0.50732421875, 0.2108154296875, 0.14990234375, 0.050445556640625,
         -0.274658203125, 0.2437744140625, -0.0960693359375, 0.08465576171875, -0.185546875,
         -0.373046875, -0.2138671875, 0.10552978515625, -0.393798828125, -0.11529541015625, 0.29638671875],
        0x45826420, 12.386762923448156),
    "sm_121a": (
        [0.0018663406372070312, 0.00140380859375, -0.0012636184692382812, -8192.0, -0.001262664794921875,
         -0.0016307830810546875, -0.001270294189453125, -0.001453399658203125, -0.0011949539184570312,
         -0.00122833251953125, -0.001918792724609375, -0.0009984970092773438, 0.0016241073608398438,
         0.0013799667358398438, -0.0011997222900390625, -0.0018930435180664062],
        [0.08990478515625, 0.018157958984375, -0.159912109375, -0.06329345703125, -0.333251953125,
         -0.1671142578125, -0.09259033203125, -0.1436767578125, -0.1116943359375, -0.0021457672119140625,
         -0.476318359375, -0.181884765625, 0.153564453125, 0.1319580078125, -0.272705078125, -0.337646484375],
        0x4401A03F, 6.452340597802951),
}


class TestH16(unittest.TestCase):
    def test_models(self):
        self.assertEqual(oracle.C_H16, 18.0)
        for target in ("sm_80", "sm_86", "sm_89"):
            self.assertEqual(oracle.H16_EXACT_MODEL[target], (8, 24))
        for target in ("sm_90", "sm_100", "sm_120", "sm_121a"):
            self.assertEqual(oracle.H16_EXACT_MODEL[target], (16, 25))
        self.assertNotIn("gfx1201", oracle.H16_EXACT_MODEL)

    def test_recorded_witnesses(self):
        for target, (a, weights, bits, raw) in WITNESSES.items():
            with self.subTest(target=target):
                q, w = np.array([a]), np.array(weights)[:, None]
                y = np.array([[bits]], np.uint32).view(np.float32).astype(np.float64)
                c = oracle.v4k_step_constant(y, q, w)
                self.assertAlmostEqual(c, raw, delta=1e-9)
                self.assertGreater(c, 4.0)
                self.assertLessEqual(c, oracle.C_H16)
                for other in WITNESSES:
                    g, p = oracle.H16_EXACT_MODEL[other]
                    value = oracle.h16_exact_step(a, weights, g=g, p=p)
                    self.assertEqual(int(np.float32(float(value)).view(np.uint32)) == bits, target == other)
                    if target == other:
                        self.assertEqual(value, Fraction(float(y[0, 0])))
                if target == "sm_121a":
                    part = q @ w
                    old_steps = np.abs(part) + np.abs(q) @ np.abs(w)
                    old = ((np.abs(y - part) - oracle.ulp(part, "f32") / 2) / (oracle.U * old_steps)).item()
                    self.assertAlmostEqual(old, 2.732442231293758, delta=1e-9)
                    self.assertLessEqual(old, 4.0)

    def test_incoming_sum(self):
        # The first step gives 2. All 16 terms in the next step fall below both alignment grids.
        a = np.array([2.0] + [0.0] * 15 + [2.0 ** -13] * 16)
        w = np.array([1.0] * 16 + [2.0 ** -13] * 16)
        for g, p in ((8, 24), (16, 25)):
            acc = oracle.h16_exact_step(a[:16], w[:16], g=g, p=p)
            self.assertEqual(acc, 2)
            self.assertEqual(oracle.h16_exact_step(a[16:], w[16:], acc, g, p), 2)
            self.assertEqual(oracle.h16_exact_step(a[16:], w[16:], g=g, p=p), Fraction(1, 2**22))
        # The absolute terms total 2 in step one and 2 + 2^-22 in step two.
        c = oracle.v4k_step_constant(np.array([[2.0]]), a[None, :], w[:, None])
        self.assertEqual(c, 4.0 / (4.0 + 2.0 ** -22))

    def test_exact_exponent(self):
        # This value rounds to zero in FP64. Truncation keeps 24 significant bits of 1/3.
        scale = Fraction(1, 2**1100)
        a = [-scale / 3] + [0] * 15
        self.assertEqual(oracle.h16_exact_step(a, [1] * 16), -scale * Fraction(11184810, 2**25))

    def test_bit_check(self):
        q = np.zeros((1, 16))
        q[0, 0] = 1
        w = np.eye(16, 2)
        y = np.array([[1.0 + 2.0 ** -23, -0.0]])
        self.assertLess(oracle.v4k_step_constant(y, q, w), oracle.C_H16)
        for worst_only in (False, True):
            check = oracle.v4k_exact_check("linear", y, q, w, (8, 24), worst_only)
            self.assertEqual(check["elements"], 1 if worst_only else 2)
            self.assertEqual(check["mismatches"], 1)
            self.assertEqual((check["expected"], check["actual"]), ("0x3f800000", "0x3f800001"))

    def test_down_operands(self):
        # The smallest FP32 subnormal needs both scale factors.
        act = np.array([[65536.0, 32768.0], [65535.99609375, 8192.0], [2.0 ** -149, 0]], np.float32)
        e, q = oracle.moe_rowexp(act)
        np.testing.assert_array_equal(e, [3, 2, -162])
        np.testing.assert_array_equal(q, [[8192, 4096], [16384, 2048], [8192, 0]])

    def test_zero_and_nonfinite(self):
        q, w = np.zeros((1, 16)), np.ones((16, 1))
        for y in (np.inf, -np.inf, np.nan):
            self.assertEqual(oracle.v4k_step_constant(np.array([[y]]), q + 1, w), np.inf)
        self.assertEqual(oracle.v4k_step_constant(np.zeros((1, 1)), q, w), 0.0)
        self.assertEqual(oracle.v4k_step_constant(np.ones((1, 1)), q, w), np.inf)
        self.assertEqual(oracle.v4k_step_constant(np.empty((0, 1)), q[:0], w), 0.0)

    def test_positive_tiles(self):
        book = oracle.urtq_codebook()
        self.assertEqual(book.shape, (1021,))
        self.assertEqual(hashlib.sha256(book.tobytes()).hexdigest(), oracle.BOOK_SHA)
        for k2 in (*range(2, 15), 16):
            with self.subTest(k2=k2):
                words = oracle.same_sign_words(k2)
                self.assertEqual(words.dtype, np.int16)
                self.assertGreater(words.size, 0)
                for i in range(0, words.size, 128):
                    tiles = np.repeat(words[i:i + 128, None, None], 8 * k2, axis=2)
                    self.assertTrue(np.all(oracle.urtq_values(oracle.unpack_any(tiles, k2)) > 0))

    def test_inputs(self):
        for K, N in ((16, 256), (128, 64)):
            for regime in ("wide_exp", "adversarial_trunc", "positive"):
                with self.subTest(K=K, regime=regime):
                    args = (512, K, N, 6, regime)
                    tr, a, w = oracle.v4k_make_inputs(np.random.default_rng(101), *args)
                    repeat = oracle.v4k_make_inputs(np.random.default_rng(101), *args)
                    for x, other in zip((tr, a, w), repeat):
                        np.testing.assert_array_equal(x, other)
                    self.assertEqual((tr.shape, a.shape, w.shape), ((K // 16, N // 16, 48), (512, K), (K, N)))
                    self.assertEqual((tr.dtype, a.dtype, w.dtype), (np.int16, np.float16, np.float64))
                    peak = np.abs(a.astype(np.float32)).max(axis=1)
                    self.assertTrue(np.all((peak >= 8192) & (peak < 16384)))
                    self.assertTrue(np.all(a[:, 0] != 0))
                    if regime == "positive":
                        self.assertTrue(np.all(a > 0) and np.all(w > 0))

    def test_stable_sort(self):
        tree = ast.parse(SOURCE.read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "attr", getattr(n.func, "id", None)) == "argsort"]
        self.assertTrue(calls)
        for call in calls:
            self.assertTrue(any(kw.arg == "kind" and isinstance(kw.value, ast.Constant) and kw.value.value == "stable"
                                for kw in call.keywords), f"argsort at line {call.lineno} must use a stable sort")


if __name__ == "__main__":
    unittest.main()
