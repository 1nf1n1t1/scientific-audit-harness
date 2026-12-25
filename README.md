# scientific-audit-harness

A lightweight, domain-agnostic Python harness for **offline human-in-the-loop attestation** and **leakage-free statistical robustness evaluation** in scientific machine learning and scientometrics.

## Components

### 1. Offline Dual-Reviewer Attestation Gate (`attestation_gate.py`)
Built around a clear socio-technical boundary: automated scripts verify byte-level file provenance (`SHA-256`), schema completeness, and reviewer independence, while substantive scientific validity requires documented dual-reviewer human attestation plus third-party adjudication.

- Initializes non-destructive CSV audit tables (`manifest.csv`, `candidates.csv`, `reviews_a.csv`, `reviews_b.csv`, `adjudicated.csv`, `gold_set.csv`).
- Verifies every local source file against its recorded `SHA-256` digest before accepting candidate claims.
- Enforces three-way reviewer independence (Reviewer A, Reviewer B, and Adjudicator must be distinct IDs).
- Computes strict support precision, candidate recall against confirmed gold positives, and unweighted Cohen's kappa, issuing a deterministic `GO` or `NO_GO` status with explicit blocker codes.

### 2. Leakage-Free Split Guards & Bootstrap Robustness (`robustness_eval.py`)
Standard random splits silently leak document-level signal when multiple extracted measurements originate from the same publication. This module provides reusable guards and non-parametric stability checks:

- `group_kfold_indices` & `assert_no_group_leakage`: deterministic paper-grouped K-fold splits with hard zero-overlap assertions.
- `temporal_split_indices`: strict forward-time holdout partitioning (`train <= cutoff < test`).
- `spearman_bootstrap_ci` & `citation_window_sensitivity`: deterministic percentile bootstrap confidence intervals for Spearman rank correlations across varying evaluation windows, plus clean diagnostic figure export (`plot_robustness_summary`).

## Synthetic Data Notice

All CLI demos and unit tests run exclusively on **synthetic data** generated deterministically from fixed random seeds. No proprietary, unpublished, or laboratory datasets are included.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run the unit test suite (10 tests covering attestation blockers, Cohen's kappa, leakage assertions, and bootstrap determinism):

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Run the two reproducible CLI demos:

```bash
PYTHONPATH=src python -m scientific_audit_harness.cli attestation-demo --out-dir out
PYTHONPATH=src python -m scientific_audit_harness.cli robustness-demo --out-dir out
```

## Limitations

- Reviewer independence is checked on ID strings in the CSV files only; there is no authentication or signing of reviewers.
- Source integrity relies on digests recorded in `manifest.csv`, which the same person may edit. For real use, anchor the manifest in version control or a signed registry.
- Duplicate `claim_id` rows are reported as blockers (`DUPLICATE_CLAIM_ID`) instead of being silently overwritten.

## License

MIT License.
