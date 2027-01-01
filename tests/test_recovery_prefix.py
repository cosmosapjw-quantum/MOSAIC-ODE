"""Calibration-only cold gate probe. No GPU or idle host required."""
import json
from pathlib import Path
import subprocess
import unittest

BIN = Path(__file__).resolve().parents[1] / "build-verify/mosaic_cohort_cowork_v10p"
BASE = ["--phase", "cold", "--arm", "B", "--cal-case", "0", "--route", "RODAS5P_BANDED",
        "--cold-mode", "causal-gate", "--rtol", "1e-6", "--atol", "1e-8",
        "--lib", "/nonexistent/mosaic-no-companion.so"]
BOUNDS = ["--cpu-est-ns", "100000000000", "--gpu-est-ns", "10000000",
          "--cold-init-ns", "1000000000"]
FLAG = ["--probe-prefix-budget"]


@unittest.skipUnless(BIN.exists(), "build the cohort target in build-verify")
class Probe(unittest.TestCase):
    def invoke(self, args, code=0):
        p = subprocess.run([str(BIN), *args], capture_output=True, timeout=120)
        self.assertEqual(p.returncode, code, p.stderr)
        return p.stdout, json.loads(p.stderr) if code == 0 else None

    def test_denied_or_missing_limits(self):
        for flag in ("--case", "--cal-case"):
            base = BASE.copy()
            base[4] = flag
            for bounds in (BOUNDS[:-2], BOUNDS[:-1]+["0.5"], BOUNDS[:-1]+["-1"],
                           BOUNDS[:-1]+["1e20"], BOUNDS[:-1]+["nan"]):
                self.invoke(base + FLAG + bounds, 2)
        base[4] = "--case"
        self.invoke(base + FLAG + BOUNDS, 2)

    def test_probe_is_not_automatic_and_resume_is_exact(self):
        out, rec = self.invoke(BASE + BOUNDS)
        self.assertEqual(rec["gate_decision"], "CausalGateCpuAbstain")
        self.assertTrue(out)
        # At 80% before accounting for any elapsed expense, reject.
        for cost, expected in (("1262500000", "PrefixProbeCpu"),
                               (BOUNDS[1], "PrefixProbeGpuAttempt")):
            data, probe = self.invoke(BASE + FLAG + [BOUNDS[0], cost, *BOUNDS[2:]])
            self.assertEqual(probe["cold_mode"], "prefix-budget-probe")
            self.assertEqual(probe["gate_decision"], expected)
            self.assertEqual(probe["gpu_error_fallbacks"], int(expected.endswith("Attempt")))
            self.assertEqual(probe["counters"]["fallbacks"], int(expected.endswith("Attempt")))
            self.assertFalse(probe["gpu"])
            self.assertFalse(probe["companion_loaded"])
            self.assertEqual(data, out)
