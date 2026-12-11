"""Adversarial checks for label-exposed score-feasibility bounds."""

from __future__ import annotations

import gzip
import importlib.util
import itertools
import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "diagnose_receipt_recoverability_v1.py"
SPEC = importlib.util.spec_from_file_location("receipt_recoverability", SCRIPT)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def panel(first, second, group="one"):
    value = {"group_id": group, "scores": {"B1": first, "B2": second}}
    value["diagnostics"] = diagnostic.panel_diagnostics(value)
    return value


class ScalarFeasibilityTests(unittest.TestCase):
    def test_interleaved_own_and_nuisance(self):
        self.assertEqual(diagnostic.scalar_max_correct((0, 2, 1, 3), (0, 0, 1, 1)), 3)

    def test_ties_cannot_be_split_and_constants_are_allowed(self):
        self.assertEqual(diagnostic.scalar_max_correct((0, 0, 0, 0), (0, 0, 1, 1)), 2)
        self.assertEqual(diagnostic.scalar_max_correct((2, 2, 1, 1), (0, 0, 1, 1)), 2)
        self.assertEqual(diagnostic.scalar_max_correct((0, 0, 1, 1), (0, 0, 1, 1)), 4)
        self.assertEqual(diagnostic.scalar_max_correct((1, 1), (0, 0)), 2)
        self.assertEqual(diagnostic.scalar_max_correct((1, 1), (1, 1)), 2)

    def test_negative_orientation_can_be_perfect_when_positive_orientation_fails(self):
        p = panel((1, 1, 0, 0), (1, 0, 1, 0))
        summary = diagnostic.summarize([p])
        for head in diagnostic.LABELS:
            self.assertEqual(p["diagnostics"][head]["scalar_max_correct"], 2)
            self.assertEqual(p["diagnostics"][head]["scalar_either_orientation_max_correct"], 4)
            for level in ("global", "context", "panel"):
                self.assertEqual(
                    summary["heads"][head][f"{level}_either_orientation_oracle_max_correct_rows"], 4
                )
        self.assertEqual(
            summary["both_receipts"]["panel_scalar_either_orientation_perfect_panels"], 1
        )

    def test_all_small_tied_orders_match_independent_partition_enumeration(self):
        labels = (0, 0, 1, 1)
        for scores in itertools.product((-1, 0, 1), repeat=4):
            expected = max(
                sum(int(s > cutoff) == y for s, y in zip(scores, labels))
                for cutoff in (-2, -1, -0.5, 0, 0.5, 1, 2)
            )
            self.assertEqual(diagnostic.scalar_max_correct(scores, labels), expected)

    def test_global_context_panel_hierarchy_can_be_strict(self):
        panels = [
            panel((-4, -4, -3, -3), (-4, -3, -4, -3), "a"),
            panel((3, 3, 4, 4), (3, 4, 3, 4), "a"),
            panel((10, 10, 11, 11), (10, 11, 10, 11), "b"),
        ]
        summary = diagnostic.summarize(panels)
        for head in diagnostic.LABELS:
            result = summary["heads"][head]
            self.assertEqual(result["global_cutoff_oracle_max_correct_rows"], 8)
            self.assertEqual(result["context_cutoff_oracle_max_correct_rows"], 10)
            self.assertEqual(result["panel_cutoff_oracle_max_correct_rows"], 12)
            self.assertEqual(result["global_either_orientation_oracle_max_correct_rows"], 8)
            self.assertEqual(result["context_either_orientation_oracle_max_correct_rows"], 10)
            self.assertEqual(result["panel_either_orientation_oracle_max_correct_rows"], 12)


class ExactGeometryTests(unittest.TestCase):
    def intersect(self, a, b, c, d):
        points = [tuple(map(Fraction, point)) for point in (a, b, c, d)]
        return diagnostic.segment_intersection_kind(*points)

    def test_crossing_touch_collinear_and_disjoint(self):
        self.assertEqual(self.intersect((0, 0), (2, 2), (0, 2), (2, 0)), "proper_cross")
        self.assertEqual(self.intersect((0, 0), (1, 0), (1, 0), (2, 1)), "touch_or_collinear")
        self.assertEqual(self.intersect((0, 0), (3, 0), (1, 0), (2, 0)), "touch_or_collinear")
        self.assertIsNone(self.intersect((0, 0), (1, 0), (2, 0), (3, 0)))
        self.assertIsNone(self.intersect((0, 0), (0, 0), (1, 1), (1, 1)))

    def test_subnormal_saved_float_gap_is_not_collapsed_by_epsilon(self):
        tiny = math.ulp(0.0)
        self.assertIsNone(self.intersect((0.0, 0.0), (1.0, 0.0), (0.0, tiny), (1.0, tiny)))

    def test_scalar_failure_can_coexist_with_invertible_joint_scores(self):
        # s1 = B1 + 2 B2; s2 = 2 B1 + B2. Each individual head interleaves.
        p = panel((0, 2, 1, 3), (0, 1, 2, 3))
        for head in diagnostic.LABELS:
            self.assertEqual(p["diagnostics"][head]["scalar_max_correct"], 3)
            self.assertEqual(p["diagnostics"][head]["scalar_either_orientation_max_correct"], 3)
            self.assertIsNone(p["diagnostics"][head]["segment_intersection_kind"])
        self.assertEqual(
            diagnostic.summarize([p])["both_receipts"][
                "panel_2d_affine_separators_feasible_panels"
            ],
            1,
        )
        self.assertEqual(
            diagnostic.summarize([p])["both_receipts"][
                "panel_scalar_either_orientation_perfect_panels"
            ],
            0,
        )

    def test_shared_points_rule_out_first_bit_but_preserve_second(self):
        result = diagnostic.receipt_geometry((0, 1, 0, 1), (0, 1, 0, 1))
        self.assertEqual(result["B1"], "touch_or_collinear")
        self.assertIsNone(result["B2"])

    def test_xor_diagonal_partition_has_a_proper_crossing(self):
        result = diagnostic.receipt_geometry((0, 1, 0, 1), (0, 1, 1, 0))
        self.assertEqual(result["B1"], "proper_cross")
        self.assertIsNone(result["B2"])

    def test_translation_preserves_feasibility_on_exact_representable_toy(self):
        before = diagnostic.receipt_geometry((0, 2, 1, 3), (0, 1, 2, 3))
        after = diagnostic.receipt_geometry((4, 6, 5, 7), (-4, -3, -2, -1))
        self.assertEqual(before, after)


class OutputSafetyTests(unittest.TestCase):
    def test_gzip_is_time_and_platform_header_independent_and_new_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.json.gz"
            diagnostic.write_new(output, {"labels": [0, 1]})
            raw = output.read_bytes()
            self.assertEqual(raw[4:8], b"\x00" * 4)
            self.assertEqual(raw[9], 255)
            self.assertEqual(json.loads(gzip.decompress(raw)), {"labels": [0, 1]})
            with self.assertRaises(FileExistsError):
                diagnostic.write_new(output, {"labels": [1, 0]})
            self.assertEqual(output.read_bytes(), raw)

    def test_existing_output_rejected_before_inputs_are_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Output must be a new path"):
                diagnostic.run(Path(temporary) / "missing-input", Path(temporary))

    def expected_fixture(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json.gz").write_bytes(
            gzip.compress(b'{"padding":"' + b"abcdef" * 1024 + b'"}\n', mtime=0)
        )
        (directory / "README.md").write_bytes(b"frozen expected member\n")
        manifest = {
            "schema": "receipt-recoverability-feasibility-manifest-v1",
            "status": "complete",
            "created_at": "old-time",
            "source_sha256": "source-hash",
            "reused_validation_helper": {"sha256": "helper-hash"},
            "inputs_sha256": {"input": "input-hash"},
            "outputs": {
                name: {
                    "bytes": (directory / name).stat().st_size,
                    "sha256": diagnostic.digest(directory / name),
                }
                for name in ("results.json.gz", "README.md")
            },
        }
        (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

    def test_expected_source_bindings_are_exact_while_created_at_may_differ(self):
        with tempfile.TemporaryDirectory() as temporary:
            actual = self.expected_fixture(temporary)
            actual["created_at"] = "new-time"
            diagnostic.verify_expected(temporary, actual, temporary)
            actual["source_sha256"] = "changed-source"
            with self.assertRaisesRegex(ValueError, "bindings differ"):
                diagnostic.verify_expected(temporary, actual, temporary)

    def test_expected_members_are_verified_before_trusting_matching_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            actual = self.expected_fixture(temporary)
            (Path(temporary) / "results.json.gz").write_bytes(b"tampered member\n")
            with self.assertRaisesRegex(ValueError, "Changed or missing expected member"):
                diagnostic.verify_expected(temporary, actual, temporary)

    def test_compression_may_differ_but_actual_member_hashes_are_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            expected = Path(temporary) / "expected"
            actual = Path(temporary) / "actual"
            self.expected_fixture(expected)
            manifest = self.expected_fixture(actual)
            compressed = actual / "results.json.gz"
            compressed.write_bytes(
                gzip.compress(gzip.decompress(compressed.read_bytes()), compresslevel=1, mtime=1)
            )
            manifest["outputs"]["results.json.gz"] = {
                "bytes": compressed.stat().st_size,
                "sha256": diagnostic.digest(compressed),
            }
            self.assertNotEqual(
                (expected / "results.json.gz").read_bytes(), compressed.read_bytes()
            )
            diagnostic.verify_expected(expected, manifest, actual)
            compressed.write_bytes(b"tampered actual member\n")
            with self.assertRaisesRegex(ValueError, "Changed or missing actual member"):
                diagnostic.verify_expected(expected, manifest, actual)


if __name__ == "__main__":
    unittest.main()
