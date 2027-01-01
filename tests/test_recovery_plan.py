import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import validate_production_recovery as v


class RecoveryPlan(unittest.TestCase):
    def setUp(self):
        self.g = v.read(v.PLAN)
        self.s = dict(plan_id=self.g["plan_id"], decision="HOLD",
                      nodes={n["id"]: dict(status="pending", reason=None, receipt_sha256=None)
                             for n in self.g["nodes"]})

    def status(self):
        return v.inspect(self.g, self.s, lambda *_: None)

    def mark(self, key, status):
        self.s["nodes"][key].update(status=status,
            receipt_sha256="a"*64 if status in v.DONE else None,
            reason="unavailable" if status == "blocked" else None)

    def test_separate_lanes(self):
        self.assertEqual(self.status()["ready"], ["P01", "P02"])
        for i in (1, 2, 3):
            self.mark(f"P{i:02}", "achieved")
        self.mark("P05", "blocked")
        x = self.status()
        self.assertEqual(x["ready"], ["P04", "P07", "P11"])
        self.assertIn("P06", x["pending_with_failed_inputs"])
        self.assertFalse(x["launch_authority"])

    def test_failed_calibration(self):
        for i in range(1, 8):
            self.mark(f"P{i:02}", "achieved")
        self.mark("P08", "refuted_within_scope")
        self.mark("P09", "blocked")
        self.mark("P10", "running")
        with self.assertRaises(ValueError):
            self.status()
        self.mark("P10", "blocked")
        self.mark("P11", "achieved")
        self.assertEqual(self.status()["ready"], ["P12"])
        self.mark("P12", "blocked")
        with self.assertRaises(ValueError):
            self.status()

    def test_no_automatic_promotion(self):
        for n in self.g["nodes"]:
            self.mark(n["id"], "achieved")
        self.assertTrue(self.status()["closed"])
        self.assertFalse(self.status()["release_authority"])
        self.s["decision"] = "SCOPED_RC"
        with self.assertRaises(ValueError):
            self.status()

    def test_unknown_change(self):
        self.g["nodes"][-3]["needs"].remove("P08")
        with self.assertRaises(ValueError):
            self.status()
        with self.assertRaises(ValueError):
            v.unique([("status", "blocked"), ("status", "achieved")])

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as d, patch.object(v, "ROOT", Path(d)):
            self.mark("P01", "achieved")
            p = Path(d)/self.g["nodes"][0]["output"]
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps(dict(id="P01", status="achieved")))
            c = p.with_name("NODE_CLOSEOUT.json")
            c.write_text(json.dumps(dict(id="P01", status="achieved", inputs={"x": "e"*64},
                source_commit="d"*40, source_tree="b"*40, independent_review="fixture",
                commands=["test"], failures=[], environment={"host": "test"}, output_sha256=v.digest(p))))
            self.s["nodes"]["P01"]["receipt_sha256"] = v.digest(c)
            self.assertEqual(v.inspect(self.g, self.s)["ready"], ["P02"])
            self.mark("P02", "blocked")
            other = v.input_digest(self.s["nodes"]["P02"])
            self.s["nodes"]["P02"]["reason"] = "new failure"
            self.assertNotEqual(other, v.input_digest(self.s["nodes"]["P02"]))
            fake = dict(self.g["nodes"][0], needs=["P02"])
            with self.assertRaisesRegex(ValueError, "stale input P02"):
                v.check_files(fake, self.s["nodes"]["P01"], self.s["nodes"])
            p.write_text("{}")
            with self.assertRaises(ValueError):
                v.inspect(self.g, self.s)
