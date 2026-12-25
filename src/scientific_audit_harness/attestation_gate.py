"""Offline dual-reviewer human attestation gate with SHA-256 source-byte verification.

Design principle:
  Automated software checks verify byte-level source provenance, completeness, and
  independence constraints; substantive scientific validity requires documented
  dual-reviewer human attestation and third-party adjudication.
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path
from typing import Any

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VALID_DECISIONS = {"SUPPORTED", "REJECTED", "UNCERTAIN"}

MANIFEST_COLUMNS = ["doc_id", "source_path", "source_sha256"]
CANDIDATE_COLUMNS = [
    "claim_id",
    "doc_id",
    "source_sha256",
    "locator",
    "extracted_claim",
    "predicted_label",
]
REVIEW_COLUMNS = [
    "claim_id",
    "reviewer_id",
    "decision",
    "source_verified",
    "condition_verified",
    "quote_verified",
    "verbatim_quote",
]
ADJUDICATION_COLUMNS = [
    "claim_id",
    "reviewer_a_id",
    "reviewer_b_id",
    "adjudicator_id",
    "decision",
    "source_verified",
    "condition_verified",
    "quote_verified",
    "verbatim_quote",
]
GOLD_COLUMNS = ["gold_id", "doc_id", "matched_claim_id", "confirmed_positive"]

WORKSPACE_SCHEMAS = {
    "manifest.csv": MANIFEST_COLUMNS,
    "candidates.csv": CANDIDATE_COLUMNS,
    "reviews_a.csv": REVIEW_COLUMNS,
    "reviews_b.csv": REVIEW_COLUMNS,
    "adjudicated.csv": ADJUDICATION_COLUMNS,
    "gold_set.csv": GOLD_COLUMNS,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], headers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path, required_cols: list[str], blockers: list[str]) -> list[dict[str, str]]:
    if not path.exists():
        blockers.append(f"MISSING_FILE:{path.name}")
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = sorted(set(required_cols) - set(fields))
        if missing:
            blockers.append(f"MISSING_COLUMNS:{path.name}:{missing}")
            return []
        return [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]


def init_attestation_workspace(workspace: Path) -> None:
    """Create missing attestation CSV tables without overwriting existing manual edits."""
    workspace.mkdir(parents=True, exist_ok=True)
    for filename, cols in WORKSPACE_SCHEMAS.items():
        target = workspace / filename
        if not target.exists():
            write_csv(target, [], cols)


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float | None:
    """Compute unweighted Cohen's kappa between two aligned categorical label sequences."""
    if len(labels_a) != len(labels_b) or not labels_a:
        return None
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    p_obs = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_exp = sum(
        (labels_a.count(cat) / n) * (labels_b.count(cat) / n)
        for cat in categories
    )
    if abs(1.0 - p_exp) < 1e-12:
        return 1.0 if abs(1.0 - p_obs) < 1e-12 else 0.0
    return (p_obs - p_exp) / (1.0 - p_exp)


def _is_fully_attested_support(row: dict[str, str]) -> bool:
    return (
        row.get("decision") == "SUPPORTED"
        and row.get("source_verified") == "YES"
        and row.get("condition_verified") == "YES"
        and row.get("quote_verified") == "YES"
        and len(row.get("verbatim_quote", "")) >= 8
    )


def evaluate_workspace(
    workspace: Path,
    min_gold_positives: int = 5,
    min_strict_precision: float = 0.90,
    min_candidate_recall: float = 0.80,
    min_cohens_kappa: float = 0.60,
) -> dict[str, Any]:
    """Audit an offline dual-reviewer workspace and issue a deterministic GO or NO_GO decision."""
    blockers: list[str] = []
    tables = {
        name: _read_csv(workspace / name, cols, blockers)
        for name, cols in WORKSPACE_SCHEMAS.items()
    }

    manifest = tables["manifest.csv"]
    candidates = tables["candidates.csv"]
    for fname in ("candidates.csv", "reviews_a.csv", "reviews_b.csv", "adjudicated.csv"):
        ids = [r.get("claim_id", "") for r in tables[fname]]
        for dup in sorted({i for i in ids if i and ids.count(i) > 1}):
            blockers.append(f"DUPLICATE_CLAIM_ID:{fname}:{dup}")

    rev_a = {r["claim_id"]: r for r in tables["reviews_a.csv"] if r.get("claim_id")}
    rev_b = {r["claim_id"]: r for r in tables["reviews_b.csv"] if r.get("claim_id")}
    adj_rows = {r["claim_id"]: r for r in tables["adjudicated.csv"] if r.get("claim_id")}
    gold_rows = tables["gold_set.csv"]

    # 1. Verify local source byte hashes declared in manifest
    verified_hashes: dict[str, str] = {}
    if not manifest:
        blockers.append("EMPTY_MANIFEST")
    for row in manifest:
        doc_id = row["doc_id"]
        expected = row["source_sha256"]
        src_path = Path(row["source_path"])
        if not src_path.is_absolute():
            src_path = workspace / src_path
        if not SHA256_RE.match(expected):
            blockers.append(f"INVALID_SHA256:{doc_id}")
            continue
        if not src_path.is_file():
            blockers.append(f"MISSING_SOURCE_FILE:{doc_id}")
            continue
        actual = sha256_file(src_path)
        if actual != expected:
            blockers.append(f"SHA256_MISMATCH:{doc_id}")
            continue
        verified_hashes[doc_id] = actual

    # 2. Verify candidate hash alignment and dual-reviewer independence
    if not candidates:
        blockers.append("EMPTY_CANDIDATES")

    aligned_a: list[str] = []
    aligned_b: list[str] = []
    predicted_supported = 0
    attested_supported = 0

    for cand in candidates:
        cid = cand["claim_id"]
        doc_id = cand["doc_id"]
        if doc_id not in verified_hashes or cand["source_sha256"] != verified_hashes[doc_id]:
            blockers.append(f"CANDIDATE_UNVERIFIED_SOURCE:{cid}")

        ra = rev_a.get(cid)
        rb = rev_b.get(cid)
        adj = adj_rows.get(cid)
        if not ra or not rb or not adj:
            blockers.append(f"INCOMPLETE_REVIEW_CHAIN:{cid}")
            continue

        if ra["decision"] not in VALID_DECISIONS or rb["decision"] not in VALID_DECISIONS:
            blockers.append(f"INVALID_REVIEW_DECISION:{cid}")
            continue

        ids = {ra["reviewer_id"], rb["reviewer_id"], adj["adjudicator_id"]}
        if len(ids) < 3 or "" in ids:
            blockers.append(f"REVIEWER_INDEPENDENCE_VIOLATION:{cid}")

        aligned_a.append(ra["decision"])
        aligned_b.append(rb["decision"])

        if cand["predicted_label"] == "SUPPORTED":
            predicted_supported += 1
            if _is_fully_attested_support(adj):
                attested_supported += 1

    # 3. Compute strict precision, candidate recall, and Cohen's kappa
    strict_precision = (
        attested_supported / predicted_supported if predicted_supported > 0 else None
    )
    kappa = compute_cohens_kappa(aligned_a, aligned_b)

    confirmed_gold = [g for g in gold_rows if g.get("confirmed_positive") == "YES"]
    cand_ids = {c["claim_id"] for c in candidates}
    matched_gold = [g for g in confirmed_gold if g.get("matched_claim_id") in cand_ids]
    candidate_recall = (
        len(matched_gold) / len(confirmed_gold) if confirmed_gold else None
    )

    if len(confirmed_gold) < min_gold_positives:
        blockers.append(f"INSUFFICIENT_GOLD_POSITIVES:{len(confirmed_gold)}<{min_gold_positives}")
    if strict_precision is None or strict_precision < min_strict_precision:
        blockers.append(f"PRECISION_BELOW_THRESHOLD:{strict_precision}")
    if candidate_recall is None or candidate_recall < min_candidate_recall:
        blockers.append(f"RECALL_BELOW_THRESHOLD:{candidate_recall}")
    if kappa is None or kappa < min_cohens_kappa:
        blockers.append(f"KAPPA_BELOW_THRESHOLD:{kappa}")

    status = "GO" if not blockers else "NO_GO"
    return {
        "status": status,
        "blockers": blockers,
        "metrics": {
            "verified_documents": len(verified_hashes),
            "candidate_count": len(candidates),
            "confirmed_gold_positives": len(confirmed_gold),
            "strict_support_precision": round(strict_precision, 4) if strict_precision is not None else None,
            "candidate_recall": round(candidate_recall, 4) if candidate_recall is not None else None,
            "inter_annotator_kappa": round(kappa, 4) if kappa is not None else None,
        },
    }
