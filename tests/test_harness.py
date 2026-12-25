"""Unit tests for offline dual-reviewer attestation and leakage-free robustness evaluation."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from scientific_audit_harness.attestation_gate import (
    ADJUDICATION_COLUMNS,
    CANDIDATE_COLUMNS,
    GOLD_COLUMNS,
    MANIFEST_COLUMNS,
    REVIEW_COLUMNS,
    compute_cohens_kappa,
    evaluate_workspace,
    init_attestation_workspace,
    write_csv,
)
from scientific_audit_harness.robustness_eval import (
    assert_no_group_leakage,
    generate_synthetic_benchmark,
    group_kfold_indices,
    plot_robustness_summary,
    spearman_bootstrap_ci,
    temporal_split_indices,
)


def _populate_valid_workspace(ws: Path, n_supported: int = 5) -> None:
    init_attestation_workspace(ws)
    doc = ws / "doc1.txt"
    doc.write_bytes(b"Synthetic primary literature text bytes.")
    digest = hashlib.sha256(doc.read_bytes()).hexdigest()

    write_csv(ws / "manifest.csv", [{"doc_id": "D1", "source_path": "doc1.txt", "source_sha256": digest}], MANIFEST_COLUMNS)

    candidates, rev_a, rev_b, adj, gold = [], [], [], [], []
    for i in range(n_supported + 1):
        cid = f"C_{i}"
        label = "SUPPORTED" if i < n_supported else "REJECTED"
        candidates.append(
            {
                "claim_id": cid,
                "doc_id": "D1",
                "source_sha256": digest,
                "locator": f"p.{i+1}",
                "extracted_claim": f"Synthetic claim {i}",
                "predicted_label": label,
            }
        )
        for rid, rows in (("REV_A", rev_a), ("REV_B", rev_b)):
            rows.append(
                {
                    "claim_id": cid,
                    "reviewer_id": rid,
                    "decision": label,
                    "source_verified": "YES",
                    "condition_verified": "YES",
                    "quote_verified": "YES",
                    "verbatim_quote": f"Verified quote text for claim {i}.",
                }
            )
        adj.append(
            {
                "claim_id": cid,
                "reviewer_a_id": "REV_A",
                "reviewer_b_id": "REV_B",
                "adjudicator_id": "ADJ_C",
                "decision": label,
                "source_verified": "YES",
                "condition_verified": "YES",
                "quote_verified": "YES",
                "verbatim_quote": f"Verified quote text for claim {i}.",
            }
        )
        if i < n_supported:
            gold.append({"gold_id": f"G_{i}", "doc_id": "D1", "matched_claim_id": cid, "confirmed_positive": "YES"})

    write_csv(ws / "candidates.csv", candidates, CANDIDATE_COLUMNS)
    write_csv(ws / "reviews_a.csv", rev_a, REVIEW_COLUMNS)
    write_csv(ws / "reviews_b.csv", rev_b, REVIEW_COLUMNS)
    write_csv(ws / "adjudicated.csv", adj, ADJUDICATION_COLUMNS)
    write_csv(ws / "gold_set.csv", gold, GOLD_COLUMNS)


class AttestationGateTests(unittest.TestCase):
    def test_empty_workspace_is_no_go(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            init_attestation_workspace(ws)
            res = evaluate_workspace(ws)
            self.assertEqual(res["status"], "NO_GO")
            self.assertIn("EMPTY_MANIFEST", res["blockers"])

    def test_valid_dual_reviewer_workspace_passes_go(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _populate_valid_workspace(ws, n_supported=5)
            res = evaluate_workspace(ws)
            self.assertEqual(res["status"], "GO")
            self.assertEqual(res["metrics"]["strict_support_precision"], 1.0)
            self.assertEqual(res["metrics"]["candidate_recall"], 1.0)
            self.assertEqual(res["metrics"]["inter_annotator_kappa"], 1.0)

    def test_tampered_source_file_blocks_go(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _populate_valid_workspace(ws, n_supported=5)
            (ws / "doc1.txt").write_bytes(b"Tampered bytes after manifest generation.")
            res = evaluate_workspace(ws)
            self.assertEqual(res["status"], "NO_GO")
            self.assertTrue(any(b.startswith("SHA256_MISMATCH") for b in res["blockers"]))

    def test_self_adjudication_violates_independence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _populate_valid_workspace(ws, n_supported=5)
            text = (ws / "adjudicated.csv").read_text(encoding="utf-8-sig").replace("ADJ_C", "REV_A")
            (ws / "adjudicated.csv").write_text(text, encoding="utf-8-sig")
            res = evaluate_workspace(ws)
            self.assertEqual(res["status"], "NO_GO")
            self.assertTrue(any(b.startswith("REVIEWER_INDEPENDENCE_VIOLATION") for b in res["blockers"]))

    def test_duplicate_claim_ids_are_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            _populate_valid_workspace(ws, n_supported=5)
            lines = (ws / "reviews_a.csv").read_text(encoding="utf-8-sig").splitlines()
            lines.append(lines[1])
            (ws / "reviews_a.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
            res = evaluate_workspace(ws)
            self.assertEqual(res["status"], "NO_GO")
            self.assertTrue(any(b.startswith("DUPLICATE_CLAIM_ID") for b in res["blockers"]))

    def test_cohens_kappa_known_case(self) -> None:
        a = ["A", "A", "B", "B", "A", "B"]
        b = ["A", "B", "B", "B", "A", "B"]
        kappa = compute_cohens_kappa(a, b)
        self.assertIsNotNone(kappa)
        self.assertGreater(kappa, 0.6)
        self.assertLess(kappa, 0.7)


class RobustnessEvalTests(unittest.TestCase):
    def test_group_leakage_assertion_catches_overlap(self) -> None:
        with self.assertRaises(ValueError):
            assert_no_group_leakage(["P1", "P2", "P3"], ["P3", "P4"])

    def test_group_kfold_has_zero_overlap_and_covers_all_indices(self) -> None:
        groups = [f"PAPER_{i // 4}" for i in range(60)]
        folds = group_kfold_indices(groups, n_splits=5, seed=7)
        seen_test = []
        for tr, te in folds:
            assert_no_group_leakage([groups[i] for i in tr], [groups[i] for i in te])
            seen_test.extend(te)
        self.assertEqual(sorted(seen_test), list(range(60)))

    def test_temporal_split_strict_ordering(self) -> None:
        years = [2019, 2020, 2021, 2022, 2023, 2024]
        tr, te = temporal_split_indices(years, cutoff_year=2022)
        self.assertEqual(tr, [0, 1, 2, 3])
        self.assertEqual(te, [4, 5])

    def test_spearman_bootstrap_ci_deterministic_and_bounded(self) -> None:
        x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        y = [1.1, 2.0, 2.9, 4.2, 5.1, 5.8, 7.2, 8.1, 8.9, 10.2]
        r1 = spearman_bootstrap_ci(x, y, n_boot=500, seed=123)
        r2 = spearman_bootstrap_ci(x, y, n_boot=500, seed=123)
        self.assertEqual(r1, r2)
        self.assertLessEqual(r1["ci_low"], r1["spearman_rho"])
        self.assertLessEqual(r1["spearman_rho"], r1["ci_high"])

    def test_synthetic_benchmark_and_plot_export(self) -> None:
        report = generate_synthetic_benchmark(seed=42)
        self.assertTrue(report["split_checks"]["group_overlap_verified_zero"])
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "summary.png"
            plot_robustness_summary(report, png)
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
