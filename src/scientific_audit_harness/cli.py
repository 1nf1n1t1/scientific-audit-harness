"""CLI for scientific-audit-harness demos."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scientific_audit_harness.attestation_gate import (
    ADJUDICATION_COLUMNS,
    CANDIDATE_COLUMNS,
    GOLD_COLUMNS,
    MANIFEST_COLUMNS,
    REVIEW_COLUMNS,
    evaluate_workspace,
    init_attestation_workspace,
    write_csv,
)
from scientific_audit_harness.robustness_eval import (
    generate_synthetic_benchmark,
    plot_robustness_summary,
)


def _run_attestation_demo(out_dir: Path) -> None:
    ws = out_dir / "attestation_demo_workspace"
    init_attestation_workspace(ws)

    src_dir = ws / "mock_docs"
    src_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    hashes: dict[str, str] = {}
    for i in range(1, 4):
        doc_id = f"SYN_DOC_{i:02d}"
        p = src_dir / f"{doc_id}.txt"
        p.write_text(f"Synthetic source document {doc_id} for offline attestation demo.\n", encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        hashes[doc_id] = digest
        manifest_rows.append({"doc_id": doc_id, "source_path": f"mock_docs/{doc_id}.txt", "source_sha256": digest})
    write_csv(ws / "manifest.csv", manifest_rows, MANIFEST_COLUMNS)

    candidates, rev_a, rev_b, adj, gold = [], [], [], [], []
    for i in range(1, 7):
        doc_id = f"SYN_DOC_{((i - 1) % 3) + 1:02d}"
        cid = f"CLM_{i:02d}"
        candidates.append(
            {
                "claim_id": cid,
                "doc_id": doc_id,
                "source_sha256": hashes[doc_id],
                "locator": f"p.{i}, Table 1",
                "extracted_claim": f"Synthetic parameter measurement {i} under matched condition.",
                "predicted_label": "SUPPORTED" if i <= 5 else "REJECTED",
            }
        )
        dec = "SUPPORTED" if i <= 5 else "REJECTED"
        for reviewer, target in (("REV_A", rev_a), ("REV_B", rev_b)):
            target.append(
                {
                    "claim_id": cid,
                    "reviewer_id": reviewer,
                    "decision": dec,
                    "source_verified": "YES",
                    "condition_verified": "YES",
                    "quote_verified": "YES",
                    "verbatim_quote": f"Verified verbatim quote from {doc_id} supporting record {i}.",
                }
            )
        adj.append(
            {
                "claim_id": cid,
                "reviewer_a_id": "REV_A",
                "reviewer_b_id": "REV_B",
                "adjudicator_id": "ADJ_C",
                "decision": dec,
                "source_verified": "YES",
                "condition_verified": "YES",
                "quote_verified": "YES",
                "verbatim_quote": f"Adjudicated verbatim quote from {doc_id} for record {i}.",
            }
        )
        if i <= 5:
            gold.append(
                {
                    "gold_id": f"GOLD_{i:02d}",
                    "doc_id": doc_id,
                    "matched_claim_id": cid,
                    "confirmed_positive": "YES",
                }
            )

    write_csv(ws / "candidates.csv", candidates, CANDIDATE_COLUMNS)
    write_csv(ws / "reviews_a.csv", rev_a, REVIEW_COLUMNS)
    write_csv(ws / "reviews_b.csv", rev_b, REVIEW_COLUMNS)
    write_csv(ws / "adjudicated.csv", adj, ADJUDICATION_COLUMNS)
    write_csv(ws / "gold_set.csv", gold, GOLD_COLUMNS)

    result = evaluate_workspace(ws)
    (out_dir / "attestation_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run scientific-audit-harness reproducible demos.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_att = sub.add_parser("attestation-demo", help="Run synthetic dual-reviewer offline attestation gate demo.")
    p_att.add_argument("--out-dir", type=Path, default=Path("out"))

    p_rob = sub.add_parser("robustness-demo", help="Run synthetic leakage-free split & bootstrap robustness demo.")
    p_rob.add_argument("--out-dir", type=Path, default=Path("out"))

    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "attestation-demo":
        _run_attestation_demo(args.out_dir)
    elif args.command == "robustness-demo":
        report = generate_synthetic_benchmark(seed=42)
        (args.out_dir / "robustness_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        plot_robustness_summary(report, args.out_dir / "robustness_summary.png")
        print(json.dumps(report["split_checks"], indent=2))
        print(f"Saved report and chart to: {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
